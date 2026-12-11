"""PonderLM-3: paper equations on a shared pretrained or scratch backbone.

The linear router, attention survival mask and latent fusion follow the paper.
Hybrid memory uses an explicit extension: S <- S + w * (candidate_S - S).
Zero-weight positions are identity transitions, including convolution shifts
and DeltaNet decay. This is not an author-verified hybrid implementation.
"""
from .ponderlm3_config import PonderLM3Config
from .model_common import DepthCausalLM, tail_sum
import math
import torch
from torch import nn
from torch.nn import functional as F

class PonderLM3ForCausalLM(DepthCausalLM):
    """Adaptive latent pondering port; PonderLM-2 supplies predecessor mechanics."""
    method_name = "ponderlm3"
    evaluation_options = ("ponder_eval_mode", "jacobi_iterations")

    def __init__(self, base, cfg: PonderLM3Config, model_layer_path=None):
        super().__init__(base, cfg, model_layer_path)
        self._init_backbone()
        self.extra["router"] = nn.Linear(self.width, cfg.ponder_steps + 1, bias=False)
        nn.init.normal_(self.extra["router"].weight, std=float(base.config.initializer_range))
        self._place_extra()

    def _forward_logits(self, h, pos, labels):
        scale = self.depth_config.ponder_embedding_scale
        if scale == "predecessor" or (scale == "auto" and self.depth_config.initialization_recipe == "ponderlm2"):
            # Preserve the predecessor's embedding-dtype sqrt arithmetic.
            h = h * torch.sqrt(2.5 * h.new_tensor(self.width))
        if self.training or self.depth_config.ponder_eval_mode == "jacobi":
            return self._ponder_parallel(h, pos, labels, hard=not self.training)
        return self._ponder_eval(h, pos)

    @staticmethod
    def _partial_fusion(h, p):
        """One FP32 product/accumulation rule for partial, train and eval fusion."""
        return (h.float() * p.float().unsqueeze(-1)).cumsum(-2).to(h.dtype)

    def _record_steps(self, depth, p, *, sequential):
        w = self._survival(p)
        for i in range(self.n_layers):
            self.logical[i] = depth.detach() * self.valid
            self.expected[i] = w.sum(-1).detach() * self.valid
            self.visited[i] = self.valid
        total = (depth.detach() * self.valid).sum() / self.valid.sum().clamp_min(1)
        self.components["routing/ponder_total_steps"] = total
        self.components["routing/ponder_additional_steps"] = total - self.valid.any().to(total.dtype)
        self.components["routing/ponder_sequential_execution"] = total.new_tensor(float(sequential))

    @staticmethod
    def _survival(p):
        # The observed token always exists; its weight has no router gradient.
        w = tail_sum(p)
        return torch.cat((torch.ones_like(w[...,:1]),w[...,1:]),-1)

    def _attention(self, layer, x, pos, valid, weight, cache=None):
        """Native Q/K norms, RoPE and gates, with shared cached/full mask math."""
        att = layer.self_attn
        b, t, _ = x.shape
        shape = (b, t, -1, self.head_dim)
        gate = None
        if self.backbone_type == "qwen3_5_text":
            q, gate = att.q_proj(x).view(b,t,-1,2*self.head_dim).chunk(2,-1)
            gate = gate.reshape(b,t,-1)
            q = att.q_norm(q).transpose(1,2)
            k = att.k_norm(att.k_proj(x).view(shape)).transpose(1,2)
        else:
            q, k = att.q_proj(x).view(shape), att.k_proj(x).view(shape)
            if self.backbone_type == "lfm2":
                q, k = att.q_layernorm(q), att.k_layernorm(k)
            q, k = q.transpose(1,2), k.transpose(1,2)
        v = att.v_proj(x).view(shape).transpose(1,2)
        cos, sin = self.base_model.model.rotary_emb(x, pos)
        width = cos.shape[-1]
        def rotary(z):
            part = z[..., :width]
            lo, hi = part.chunk(2,-1)
            return torch.cat((part*cos[:,None] + torch.cat((-hi,lo),-1)*sin[:,None],
                              z[...,width:]),-1)
        q, k = rotary(q), rotary(k)
        if cache is not None:
            if t != 1:
                raise ValueError("Ponder cache accepts one expanded position at a time")
            if "key" in cache:
                k = torch.cat((cache["key"],k),2)
                v = torch.cat((cache["value"],v),2)
                weight = torch.cat((cache["weight"],weight),1)
            cache.update(key=k, value=v, weight=weight)
        repeat = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(repeat,1), v.repeat_interleave(repeat,1)
        n = k.shape[2]
        allowed = None
        causal = cache is None and bool(valid.all())
        if cache is None and not causal:
            order = torch.arange(t,device=x.device)
            allowed = ((order[:,None] >= order[None,:])[None,None]
                       & valid[:,None,None,:])
            allowed = allowed | ((~valid)[:,None,:,None]
                                  & torch.eye(t,device=x.device,dtype=torch.bool)[None,None])
        # Padding has a safe self key solely to keep its discarded output finite.
        if cache is None:
            weight = torch.where(valid,weight,torch.ones_like(weight))
        # Hard-pruned Jacobi keys must be excluded exactly, not assigned 1e-30.
        positive = weight.float().clamp_min(torch.finfo(torch.float32).tiny).log()
        log_weight = positive.masked_fill(weight <= 0, float("-inf")).to(q.dtype)[:,None,None,:]
        scale = float(getattr(att,"scaling",self.head_dim**-0.5))
        if self.depth_config.ponder_attention == "augmented":
            # Preserve QK's original scale; literal Appendix A omits this factor.
            # Pad to a multiple of 8 for fused-SDPA eligible head dimensions.
            dimension = ((self.head_dim+1+7)//8)*8
            qa = F.pad(q * (scale*math.sqrt(dimension)),(0,dimension-self.head_dim))
            ka = F.pad(k,(0,dimension-self.head_dim))
            va = F.pad(v,(0,dimension-self.head_dim))
            # Concatenation avoids in-place edits to autograd intermediates.
            q = torch.cat((qa[...,:self.head_dim],
                           qa.new_full((*qa.shape[:-1],1),math.sqrt(dimension)),
                           qa[...,self.head_dim+1:]),-1)
            k = torch.cat((ka[...,:self.head_dim],
                           log_weight.transpose(-2,-1).expand(b,ka.shape[1],n,1),
                           ka[...,self.head_dim+1:]),-1)
            v, scale = va, dimension**-0.5
            mask = allowed
        else:
            if causal:
                allowed = torch.ones(t,n,device=x.device,dtype=torch.bool).tril()[None,None]
            mask = log_weight if allowed is None else log_weight.masked_fill(~allowed,float("-inf"))
            causal = False
        dropout = float(getattr(att,"attention_dropout",0.0)) if self.training else 0.0
        meter = getattr(self,"_comparison_meter",None)
        if meter is not None:
            meter.attention(b,t,n,q.shape[1],q.shape[-1])
        if self.base_model.config._attn_implementation == "eager":
            scores = (q @ k.transpose(-2,-1))*scale
            if mask is not None:
                scores = scores.masked_fill(~mask,float("-inf")) if mask.dtype == torch.bool else scores+mask
            if causal:
                scores = scores.masked_fill(~torch.ones(t,n,device=x.device,dtype=torch.bool).tril(),float("-inf"))
            probs = scores.float().softmax(-1).to(q.dtype)
            out = F.dropout(probs,p=dropout,training=self.training) @ v
        else:
            out = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal,
                                                dropout_p=dropout,scale=scale)
        out = out[...,:self.head_dim].transpose(1,2).contiguous().reshape(b,t,-1)
        if gate is not None:
            out = out * gate.sigmoid()
        out = att.out_proj(out) if self.backbone_type == "lfm2" else att.o_proj(out)
        return out.masked_fill(~valid[...,None],0)

    @staticmethod
    def _survival_convolution(values, conv, weight, cache, key):
        """Gate the complete convolution shift, not only its new input value."""
        b,t,c = values.shape
        state = cache.get(key,values.new_zeros(b,c,conv.kernel_size[0]))
        outputs = []
        for j in range(t):
            candidate = torch.cat((state[...,1:],values[:,j,:,None]),-1)
            y = (candidate * conv.weight[:,0,:]).sum(-1)
            if conv.bias is not None:
                y = y + conv.bias
            outputs.append(y)
            # Use FP32 interpolation for BF16 states; w=0/1 retain exact endpoints.
            a = weight[:,j,None,None].float()
            state = ((1-a)*state.float()+a*candidate.float()).to(values.dtype)
        cache[key] = state
        return torch.stack(outputs,1)

    def _memory(self, layer, x, valid, weight, cache):
        """Differentiable hybrid extension with exact identity at zero survival."""
        weight = weight * valid
        x = x.masked_fill(~valid[...,None],0)
        if self.backbone_type == "lfm2":
            op = layer.conv
            B,C,z = op.in_proj(x).chunk(3,-1)
            y = self._survival_convolution(B*z,op.conv,weight,cache,"conv")
            return op.out_proj(C*y).masked_fill(~valid[...,None],0)
        op = layer.linear_attn
        b,t,_ = x.shape
        mixed = self._survival_convolution(op.in_proj_qkv(x),op.conv1d,weight,cache,"conv")
        from transformers.activations import ACT2FN
        mixed = ACT2FN[op.activation](mixed)
        q,k,v = torch.split(mixed,[op.key_dim,op.key_dim,op.value_dim],-1)
        q,k = [z.reshape(b,t,op.num_k_heads,op.head_k_dim).float() for z in (q,k)]
        v = v.reshape(b,t,op.num_v_heads,op.head_v_dim).float()
        q,k = [z*torch.rsqrt(z.square().sum(-1,keepdim=True)+1e-6) for z in (q,k)]
        q = q / math.sqrt(op.head_k_dim)
        repeat = op.num_v_heads // op.num_k_heads
        q,k = q.repeat_interleave(repeat,2),k.repeat_interleave(repeat,2)
        beta = op.in_proj_b(x).sigmoid().float()
        decay = (-op.A_log.float().exp()*F.softplus(op.in_proj_a(x).float()+op.dt_bias)).exp()
        state = cache.get("recurrent",v.new_zeros(b,op.num_v_heads,op.head_k_dim,op.head_v_dim))
        outputs = []
        for j in range(t):
            candidate = state * decay[:,j,:,None,None]
            delta = (v[:,j] - (candidate*k[:,j,:,:,None]).sum(-2))*beta[:,j,:,None]
            candidate = candidate + k[:,j,:,:,None]*delta[:,:,None,:]
            outputs.append((candidate*q[:,j,:,:,None]).sum(-2))
            a = weight[:,j,None,None,None].float()
            state = (1-a)*state+a*candidate
        cache["recurrent"] = state
        y = torch.stack(outputs,1).to(mixed.dtype).reshape(-1,op.head_v_dim)
        z = op.in_proj_z(x).reshape(-1,op.head_v_dim)
        y = op.norm(y,z).reshape(b,t,op.value_dim)
        return op.out_proj(y).masked_fill(~valid[...,None],0)

    def _ponder_pass(self, embedding, pos, valid, w, caches=None):
        h = embedding
        for i,layer in enumerate(self.base_model.model.layers):
            def block(x, layer=layer, i=i):
                cache = {} if caches is None else caches[i]
                y = getattr(layer,self.backbone.input_norm_attr)(x)
                branch = (self._attention(layer,y,pos,valid,w,cache if caches is not None else None)
                          if hasattr(layer,"self_attn") else self._memory(layer,y,valid,w,cache))
                x = x + branch
                return x + getattr(layer,self.backbone.mlp_attr)(getattr(layer,self.backbone.output_norm_attr)(x))
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                h = checkpoint(block,h,use_reentrant=False)
            else:
                h = block(h)
        return self._final_norm(h)

    def _penalty(self, h, p, labels):
        """Batch CE proxy and bottom survival mass on the same supervised slots.

        Global reduction means this distributed microbatch, not the trainer's
        gradient-accumulation window. Finite-set rounding is an explicit choice.
        """
        supervised = torch.zeros_like(self.valid)
        if labels is not None:
            if self._labels_are_next_token:
                supervised = self.valid & labels.ne(-100)
            else:
                supervised[:,:-1] = self.valid[:,:-1] & labels[:,1:].ne(-100)
        population = self.valid if self.depth_config.ponder_penalty_population == "valid" else supervised
        distributed = (self.depth_config.ponder_penalty_reduction == "global"
                       and torch.distributed.is_available() and torch.distributed.is_initialized())
        size = supervised.sum().float()
        total_size = size.clone()
        if distributed:
            torch.distributed.all_reduce(total_size)
        cumulative = self._partial_fusion(h,p)
        ratios = []
        for j in range(p.shape[-1]):
            ce_sum = self._task_loss(self.base_model.lm_head(cumulative[:,:,j]),labels).detach()*size
            if distributed:
                torch.distributed.all_reduce(ce_sum)
            ce = ce_sum / total_size.clamp_min(1)
            # Algebraically 1-sigmoid(x), without premature FP32 cancellation.
            ratios.append(torch.sigmoid(-10*(ce-0.5)))
            self.components[f"routing/ponder_partial_ce_{j}"] = ce
            self.components[f"routing/ponder_penalty_ratio_{j}"] = ratios[-1]
        values = self._survival(p)[population]
        if distributed:
            # Variable token counts require padding; remove it before selection.
            count = torch.tensor([values.shape[0]],device=p.device,dtype=torch.long)
            world = torch.distributed.get_world_size()
            counts = [torch.zeros_like(count) for _ in range(world)]
            torch.distributed.all_gather(counts,count)
            maximum = max(1,max(int(c) for c in counts))
            padded = F.pad(values,(0,0,0,maximum-values.shape[0]))
            parts = [torch.empty_like(padded) for _ in range(world)]
            torch.distributed.all_gather(parts,padded.detach())
            # DDP/DeepSpeed average rank gradients. Restore only the local
            # graph and scale its derivative so their mean is the global-batch
            # derivative. No autograd all-to-all/backend-specific collective.
            parts[torch.distributed.get_rank()] = padded.detach() + world*(padded-padded.detach())
            values = torch.cat([part[:int(n)] for part,n in zip(parts,counts)],0)
        penalty = values.sum()*0
        selected = 0.0
        active_depths = 0
        requested = 0.0
        if total_size > 0 and values.shape[0]:
            for j in range(1,p.shape[-1]):
                mass = float((ratios[j]-ratios[j-1]).clamp_min(0))*values.shape[0]
                requested += mass
                self.components[f"routing/ponder_penalty_requested_{j}"] = p.new_tensor(mass)
                count = math.floor(mass)
                convention = self.depth_config.ponder_penalty_rounding
                if convention in {"fractional_mean", "fractional_mass"} and mass > 0:
                    count = min(count,values.shape[0])
                    take = min(count+1,values.shape[0])
                    bottom = values[:,j].topk(take,largest=False).values
                    numerator = bottom[:count].sum()
                    if count < values.shape[0]:
                        numerator = numerator + (mass-count)*bottom[count]
                    # The paper's bottom mean is discontinuous at zero mass.
                    # fractional_mass is an explicit smooth sub-token ablation:
                    # full means for mass >= 1, proportionate strength below 1.
                    denominator = mass if convention == "fractional_mean" else max(1.0,mass)
                    penalty = penalty + numerator / denominator
                    selected += mass
                    active_depths += 1
                elif count:
                    penalty = penalty + values[:,j].topk(count,largest=False).values.mean()
                    selected += count
                    active_depths += 1
        self.components["routing/ponder_penalty_selected"] = p.new_tensor(selected)
        self.components["routing/ponder_penalty_population"] = p.new_tensor(values.shape[0])
        self.components["routing/ponder_penalty_requested"] = p.new_tensor(requested)
        self.components["routing/ponder_penalty_active_depths"] = p.new_tensor(active_depths)
        self.components["routing/ponder_penalty_empty"] = p.new_tensor(float(selected == 0))
        self.components["routing/ponder_penalty_unweighted"] = penalty.detach()
        self._add_loss("minimum_ponder",self.depth_config.ponder_penalty*penalty)

    def _ponder_parallel(self, embedding, pos, labels, *, hard=False):
        """Synchronous router/latent updates; hard mode is an eval approximation."""
        b, t, d = embedding.shape
        k = self.depth_config.ponder_steps
        if k == 0:
            h = self._ponder_pass(embedding, pos, self.valid, torch.ones_like(pos, dtype=embedding.dtype))
            self._record_steps(torch.ones_like(pos,dtype=torch.float32),
                               torch.ones((*pos.shape,1),device=pos.device),sequential=False)
            self.components["routing/ponder_parallel_passes"] = embedding.new_tensor(1.)
            return self.base_model.lm_head(h)
        # Progressive latent initialization follows the PonderLM-2 repository.
        stages = embedding.unsqueeze(2)
        p = torch.full((b,t,k+1), 1/(k+1), device=embedding.device)
        def weights(probabilities):
            w = self._survival(probabilities)
            return w.masked_fill(w < self.depth_config.halt_threshold,0) if hard else w
        for n in range(k):
            count = stages.shape[2]
            w = weights(p)[..., :count]
            if self.depth_config.ponder_warmup_mask == "unmasked":
                w = torch.ones_like(w)
            h = self._ponder_pass(stages.reshape(b,-1,d), pos.repeat_interleave(count,1),
                                  self.valid.repeat_interleave(count,1), w.reshape(b,-1)).view(b,t,count,d)
            p = self.extra["router"](h[:,:,0]).float().softmax(-1)
            stages = torch.cat((embedding.unsqueeze(2), h), 2)
        refinements = (int(torch.randint(2,4,(1,)).item())
                       if self.training and self.depth_config.random_jacobi_iterations else self.depth_config.jacobi_iterations)
        self.components["routing/jacobi_iterations"] = embedding.new_tensor(refinements)
        self.components["routing/ponder_parallel_passes"] = embedding.new_tensor(k+refinements+1)
        for _ in range(refinements + 1):
            w = weights(p)
            h = self._ponder_pass(stages.reshape(b,-1,d), pos.repeat_interleave(k+1,1),
                                  self.valid.repeat_interleave(k+1,1), w.reshape(b,-1)).view(b,t,k+1,d)
            p = self.extra["router"](h[:,:,0]).float().softmax(-1)
            stages = torch.cat((embedding.unsqueeze(2), h[:,:,:k]), 2)
        fusion_p = p.masked_fill(self._survival(p) < self.depth_config.halt_threshold,0) if hard else p
        fused = self._partial_fusion(h,fusion_p)[:,:,-1]
        logits = self.base_model.lm_head(fused)
        if self.training:
            self._penalty(h,p,labels)
        w = self._survival(p)
        depth = (w >= self.depth_config.halt_threshold).sum(-1).float()
        self._record_steps(depth,p,sequential=False)
        return logits


    def _ponder_eval(self, embedding, pos):
        # Cache lifetime is one forward: shared scoring calls remain independent.
        # recompute is a numerical reference, not the comparison default.
        rows = []
        distributions = embedding.new_zeros((*embedding.shape[:2],self.depth_config.ponder_steps+1),dtype=torch.float32)
        depths = embedding.new_zeros(embedding.shape[:2],dtype=torch.float32)
        for b in range(embedding.shape[0]):
            inputs, positions, weights, outputs = [], [], [], []
            caches = [{} for _ in range(self.n_layers)] if self.depth_config.ponder_eval_mode == "cached" else None
            for t in range(embedding.shape[1]):
                if not self.valid[b,t]:
                    outputs.append(torch.zeros(self.base_model.config.vocab_size, device=embedding.device, dtype=embedding.dtype))
                    continue
                inputs.append(embedding[b,t]); positions.append(pos[b,t]); weights.append(embedding.new_tensor(1.0))
                def run():
                    if caches is not None:
                        z = inputs[-1][None,None]
                        return self._ponder_pass(z,positions[-1].reshape(1,1),
                            torch.ones((1,1),device=z.device,dtype=torch.bool),
                            weights[-1].reshape(1,1),caches)[0,-1]
                    z = torch.stack(inputs)[None]
                    return self._ponder_pass(z, torch.stack(positions)[None],
                             torch.ones(z.shape[:2], device=z.device, dtype=torch.bool), torch.stack(weights)[None])[0,-1]
                h = run()
                p = self.extra["router"](h).float().softmax(-1)
                w = self._survival(p)
                latents = [h]
                executed = 1
                for j in range(1,self.depth_config.ponder_steps+1):
                    if float(w[j].detach()) < self.depth_config.halt_threshold:
                        break
                    inputs.append(h); positions.append(pos[b,t]); weights.append(w[j])
                    h = run()
                    latents.append(h)
                    executed += 1
                fused = self._partial_fusion(torch.stack(latents),p[:executed])[-1]
                outputs.append(self.base_model.lm_head(fused))
                depths[b,t] = executed
                distributions[b,t] = p.detach()
            rows.append(torch.stack(outputs))
        self._record_steps(depths,distributions,sequential=True)
        return torch.stack(rows)
