"""Shared learned graph readout for policy and predictive heads."""
import torch
from torch import nn
from src.world_model.graph_records import WIDTH


class GraphEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(WIDTH-1,32), nn.SiLU())
        self.project = nn.Sequential(nn.Linear(WIDTH-1+32,2048), nn.SiLU())
        self.compress = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048,512),
                                      nn.SiLU(), nn.Linear(512,128), nn.LayerNorm(128))

    def forward(self, raw):
        rows = raw.reshape(len(raw), -1, WIDTH)
        kind = rows[:,:,0]
        batch, pos = (kind < 0).nonzero(as_tuple=True)
        nodes = rows[batch,pos,1:]
        eb, ep = (kind > 0).nonzero(as_tuple=True)
        counts = (kind < 0).sum(1)
        offsets = counts.cumsum(0) - counts
        src = offsets[eb] + kind[eb,ep].long() - 1
        messages = self.message(rows[eb,ep,1:])
        pooled = nodes.new_zeros((len(nodes),32)).index_add_(0,src,messages)
        degree = torch.bincount(src,minlength=len(nodes)).clamp_min(1)
        features = torch.cat((nodes, pooled / degree.sqrt()[:,None]),1)
        # Bound temporary wide activations during large graph reads.
        result = nodes.new_zeros((len(raw),2048))
        for x, idx in zip(features.split(1024), batch.split(1024)):
            result.index_add_(0,idx,self.project(x))
        return self.compress(result / counts.clamp_min(1).sqrt()[:,None])
