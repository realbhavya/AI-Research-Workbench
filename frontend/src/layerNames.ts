/** Plain names for layers, used on the diagram and in the documentation. */

export interface LayerName {
  /** Short enough for a neuron-view column heading. */
  name: string;
  about: string;
}

// matched against the end of the layer's technical name, first match wins
export const KNOWN: [RegExp, string, string, string][] = [
  [/c_attn$/, "Query · Key · Value", "c_attn", "Attention, first step: turns each word into a query (what it looks for), a key (what it offers) and a value (what it passes on). That is why it gives three times as many numbers as it takes."],
  [/q_proj$/, "Query", "q_proj", "Attention: what each word is looking for."],
  [/k_proj$/, "Key", "k_proj", "Attention: what each word offers to be matched against."],
  [/v_proj$/, "Value", "v_proj", "Attention: what each word passes on when it is matched."],
  [/(attn\.c_proj|o_proj|out_proj)$/, "Attention output", "attn.c_proj, o_proj", "Attention, last step: combines what all the heads gathered."],
  [/(c_fc|up_proj|fc_in)$/, "MLP expand", "mlp.c_fc, up_proj", "The MLP's first step: spreads each word into many neurons, where much of what the model knows is used."],
  [/gate_proj$/, "MLP gate", "gate_proj", "MLP: decides how much of each expanded neuron gets through."],
  [/(mlp\.c_proj|down_proj|fc_out)$/, "MLP output", "mlp.c_proj, down_proj", "The MLP's last step: brings the neurons back to the model's width."],
  [/(wte|embed_tokens)$/, "Word vectors", "wte, embed_tokens", "A table with one row of numbers for every word piece the model knows."],
  [/lm_head$/, "Next-word scores", "lm_head", "Gives a score to every word piece, to choose the next one."],
  [/(^|\.)new\d+$/, "Added layer", "new1, new2 …", "A layer you inserted on an arrow. It starts by passing values straight through."],
  [/conv\d*$/, "Picture filters", "conv1, conv2", "Slides small filters over the picture; each filter looks for one pattern."],
  [/(lstm|gru|rnn)\d*$/, "Memory layer", "lstm, gru", "Reads the inputs one step at a time and remembers what matters."],
];

const BLOCK = /\.(?:h|layers)\.(\d+)\./;

/** "transformer.h.1.mlp.c_fc" -> 1; undefined outside a Transformer block. */
export const blockOf = (id: string) => BLOCK.exec(id)?.[1];

export function describeLayer(id: string, index: number, total: number): LayerName {
  const known = KNOWN.find(([pattern]) => pattern.test(id));
  if (known) return { name: known[1], about: known[3] };
  if (index === total - 1) return { name: "Output layer", about: "The last layer: its neurons are the model's answers." };
  return {
    name: `Hidden layer ${index + 1}`,
    about: "A layer between the input and the answer. Each neuron adds up its weighted inputs, then an activation function decides how strongly it fires.",
  };
}
