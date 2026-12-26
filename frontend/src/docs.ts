/** The reference part of the documentation: how things work. The step-by-step "how to" text comes from tutorial.ts. */

export interface DocSection {
  id: string;
  title: string;
  text?: string[];
  /** [term, meaning] pairs. */
  terms?: [string, string][];
}

export const BASICS: DocSection[] = [
  {
    id: "doc-model",
    title: "What a model is",
    text: [
      "A model is a chain of calculations. Numbers go in, each layer transforms them, and numbers come out. For a language model the input is the words so far and the output is a score for every possible next word piece.",
      "A layer is a group of neurons. A neuron multiplies each of its inputs by a weight, adds them up with a bias, and passes the result through an activation function. Changing weights changes what the model does.",
    ],
  },
  {
    id: "doc-app",
    title: "How the app works",
    text: [
      "The website you see is only the controls. A program on your computer (the backend) loads the models with PyTorch, does every calculation and every change, and sends the results back.",
      "A change is made to the copy of the model in memory. The downloaded model files are never altered. Loaded models are forgotten when the backend stops; branches and graph snapshots are saved in the workspace folder, so load the model again and click your branch.",
      "A model can run on the processor (cpu) or on an NVIDIA graphics card (cuda), chosen under “Device” when you load it. “cuda” needs the GPU version of PyTorch.",
    ],
  },
  {
    id: "doc-getback",
    title: "Undo, branches, export",
    terms: [
      ["Undo (↶ or Ctrl+Z)", "Takes back the last model change. Keeps as many steps as fit in memory: up to 10, about 4 for GPT-2. A change that fails part-way is undone automatically."],
      ["Unload (✕ next to a model)", "Frees the model's memory. Committed branches stay saved."],
      ["Experiment log", "“Download experiment log” saves every run and change with its exact request and the software versions, so it can be repeated."],
      ["Branch", "A named, saved state of one model. Commit before experimenting; click the name to go back."],
      ["Graph snapshot", "A saved copy of the whole multi-model setup in the Graph tab."],
      ["Export", "In the Code tab: your edited model as a zip that runs without this app."],
    ],
  },
];

/** How far a measurement can be trusted. */
export const TRUST: DocSection = {
  id: "doc-trust",
  title: "Can I trust this number?",
  text: [
    "A result from one prompt is an anecdote. The app measures language models on a set of held-out check sentences (under “Check sentences and rewordings” in the Blocks view) and says how many sentences a number comes from.",
  ],
  terms: [
    ["Check sentences", "Sentences never trained on. Every measurement of a language model uses them: the impact of a change, fact edits, training, circuits and the sparse autoencoder. Use ones close to your question."],
    ["Held out", "Data a method did not see while it was being fitted. Only results on held-out data show that something generalises."],
    ["Random baseline", "Circuits are compared with a random set of connections of the same size. A circuit that does not beat it explains nothing."],
    ["Zero or average", "Removed connections can be set to zero or replaced by their average effect. Zero puts the model on inputs it never saw."],
    ["Pairs (patching)", "Several clean/corrupted pairs give each layer's average and spread. Both prompts of a pair need the same number of tokens."],
    ["Samples warning", "The sparse autoencoder warns when it had too few samples for its features: treat those features as hints."],
  ],
};

export const READING: DocSection[] = [
  {
    id: "doc-cards",
    title: "The boxes (Layers view)",
    text: ["Each box is one layer that holds weights. Its plain name is on top of the box's body; its technical name, used by PyTorch and the layer list, is in the header."],
    terms: [
      ["Block 0, Block 1 …", "In a language model, which block of the stack the layer is in. Each row of boxes is one block."],
      ["Linear, Conv1D, Conv2d, LSTM", "The kind of calculation. Linear and Conv1D are the same thing: every input connects to every neuron."],
      ["768 in → 2304 neurons", "How many numbers the layer receives, and how many it produces."],
      ["learned numbers", "Weights and biases in the layer."],
      ["% zero", "The share of those numbers that are exactly 0. A newly inserted layer is almost all zeros, apart from the straight-through connections."],
      ["2304 on", "Neurons currently switched on."],
      ["soft / zero / e mute", "Neurons muted (reversible), neurons set to zero, and single connections muted."],
      ["added", "A layer you inserted."],
      ["fired", "How strongly the layer reacted to your input in “Try an input”."],
    ],
  },
  {
    id: "doc-arrows",
    title: "The arrows",
    text: [
      "An arrow means “runs next”. It stands for what goes into the layer it points to, so changing an arrow changes how that layer's input weights are applied.",
      "Not every calculation has a box. Between “Query · Key · Value” and “Attention output” the attention itself happens (words look at earlier words), and normalisation steps sit between blocks. They have no box, but the Blocks view lets you switch them.",
      "A dashed blue arrow leads to or from a layer you added. A dashed purple curve is a skip wire: it adds an earlier layer's output to a later one.",
    ],
  },
  {
    id: "doc-neurons",
    title: "Circles and lines (Neurons view)",
    text: [
      "Each column heading has two lines: what the numbers are for, then the layer's technical name and how many there are. “Into …” is the column of values arriving at a layer.",
      "Orange lines push a neuron up, blue lines push it down, thicker is stronger, and dashed lines are zero. A column shows 16 neurons at a time.",
    ],
  },
];

/** Extra explanation shown at the top of a tutorial chapter, keyed by its name. */
export const HOW_IT_WORKS: Record<string, string[]> = {
  "Change a small model": [
    "Muting hides weights behind a mask, so they can be restored. Zeroing overwrites them. Physical slicing removes neurons and makes the layer smaller. Undo reverses all three.",
    "Lower precision is imitated: the weights are rounded as that format would round them, so you see the effect on answers, not a change in speed or memory.",
  ],
  Neurons: [
    "Injecting replaces or adds to a neuron's value during one run, to see what depends on it. The weights stay as they are.",
    "A grown neuron, input or output starts with zero weights, so it changes nothing until you give it one.",
  ],
  "CNN and LSTM": [
    "A CNN reuses the same small filter at every place in a picture. An LSTM or GRU reads one step at a time and carries a memory forward.",
  ],
  "Language model surgery": [
    "A Transformer is a stack of identical blocks. In each, attention lets every word gather information from earlier words, then the MLP processes each word on its own. Both add their result to what was already there, which is why a block or part can be skipped and the text still passes through.",
    "Attention is split into heads that each follow their own pattern. Switching heads off, or scanning their importance, shows which ones an answer depends on.",
    "“Change fact” adds a small correction to one MLP layer, keyed on the subject you name, and trained to leave the same sentence unchanged for the subjects the model sees as most like yours. It reports sentences it never saw: the check sentences, the same sentence and your rewordings about other subjects (equally close ones first), and your rewordings. Give 1–3 more phrasings under “Also train on” so the fact carries over to other wordings. LoRA training instead adds small extra weights beside the model's own.",
  ],
  "Tracer: why it answers": [
    "Activations are the numbers flowing through the model for one input. Patching copies them from a run that gets the answer right into a run that does not, one layer at a time, to find where the answer is decided.",
    "Steering adds the average difference between two groups of inputs to a layer's output. A sparse autoencoder (SAE) rewrites a layer's activity as a few recurring features. Circuit discovery keeps the connections whose weight and influence on the answer are largest.",
  ],
  "Code tab": [
    "The editor holds the model's PyTorch definition. “Apply Edit” rebuilds the model from your code and carries over the weights that still fit.",
  ],
  "Several models": [
    "In the Graph tab the output of one model can feed another: input boxes supply numbers, model boxes run a model, aggregator boxes combine results and output boxes show them.",
    "Merging combines the weights of two models that have the same shape. The methods differ in how they average or choose between the two.",
  ],
};
