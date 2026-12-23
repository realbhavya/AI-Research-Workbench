import React, { useState } from "react";

const TEMPLATE = `class Part(nn.Module):
    """Takes (batch, words, width) and returns the same shape."""
    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(width, width)

    def forward(self, x):
        # the average of each word and the ones before it
        counts = torch.arange(1, x.shape[1] + 1, device=x.device).view(1, -1, 1)
        return self.mix(x.cumsum(1) / counts)
`;

/** Write a layer in PyTorch and put it into the model. */
export const PartCode: React.FC<{
  blocks: number[];
  disabled: boolean;
  onAdd: (block: number, where: "attn" | "mlp" | "beside", code: string) => void;
}> = ({ blocks, disabled, onAdd }) => {
  const [code, setCode] = useState(TEMPLATE);
  const [block, setBlock] = useState(0);
  const [where, setWhere] = useState<"attn" | "mlp" | "beside">("attn");
  return (
    <details className="card blocks-teach">
      <summary>Write your own part</summary>
      <textarea className="input mono" rows={13} aria-label="Part code" spellCheck={false} value={code}
        onChange={(e) => setCode(e.target.value)} />
      <div className="row-wrap">
        <select className="select" style={{ width: 190 }} aria-label="Where it goes" value={where}
          onChange={(e) => setWhere(e.target.value as "attn" | "mlp" | "beside")}>
          <option value="attn">instead of attention</option>
          <option value="mlp">instead of the MLP</option>
          <option value="beside">as an extra side branch</option>
        </select>
        <select className="select" style={{ width: 110 }} aria-label="Which block" value={block}
          onChange={(e) => setBlock(Number(e.target.value))}>
          {blocks.map((i) => <option key={i} value={i}>block {i}</option>)}
        </select>
        <button type="button" className="btn btn-sm btn-primary" disabled={disabled || !code.trim()}
          onClick={() => onAdd(Math.min(block, blocks.length - 1), where, code)}>
          Add my part
        </button>
      </div>
      <div className="dim">
        Call the class Part. Only torch and maths imports are allowed, but this is a filter, not a sealed box:
        run only code you trust. It starts switched out; turn its strength up to use it.
      </div>
    </details>
  );
};
