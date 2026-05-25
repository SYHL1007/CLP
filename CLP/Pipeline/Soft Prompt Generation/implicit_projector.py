import torch
import torch.nn as nn
import torch.nn.functional as F

class CollaborativeImplicitProjector(nn.Module):
    def __init__(self, 
                 embed_dim=768, 
                 llm_hidden_size=3584, 
                 num_soft_tokens=16, 
                 k_similar=5):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_soft_tokens = num_soft_tokens
        self.k_similar = k_similar
        
        self.latent_queries = nn.Parameter(torch.randn(num_soft_tokens, embed_dim))
        
        self.eq_proj = nn.Linear(embed_dim, embed_dim)
        
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size)
        )
        
        nn.init.normal_(self.mlp[-1].weight, mean=0, std=1e-5)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, query_embed, target_domain_embeds, similar_domain_embeds):
        Batch = query_embed.size(0)
        
        x_pool = torch.cat([target_domain_embeds, similar_domain_embeds], dim=1)
        
        key_padding_mask = (x_pool.abs().sum(dim=-1) == 0) 
        key_padding_mask[:, 0] = False 
        
        eq_condition = self.eq_proj(query_embed)
        q_latent_batch = self.latent_queries.unsqueeze(0).expand(Batch, -1, -1)
        q_dynamic = self.norm1(q_latent_batch + eq_condition)
        
        attn_output, _ = self.cross_attn(
            query=q_dynamic,
            key=x_pool,
            value=x_pool,
            key_padding_mask=key_padding_mask
        )
        
        H_extracted = self.norm2(q_dynamic + attn_output) 
        
        soft_prompts = self.mlp(H_extracted)
        
        return soft_prompts, H_extracted