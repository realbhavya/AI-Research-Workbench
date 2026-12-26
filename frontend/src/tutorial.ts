/** The text of the built-in tutorial. Button names in quotes are copied from the screen: keep them in step with it. */

export type Tab = "single" | "tracer" | "code" | "multi" | "bridge";

/**
 * Something on screen to outline: a CSS selector, or visible text (the button, label or summary
 * holding it is outlined; `up` widens that to the nearest ancestor matching a selector, such as a
 * whole card). Text ending in "*" matches the start of a label, for labels with a changing count.
 * A list is tried in order and the first one on screen wins.
 */
export type Target = string | { text: string; up?: string; within?: string };
export type Targets = Target | Target[];

/** A step, or a step with the part of the screen it is about. */
/** `panel` names the side panel the step points into, so the guide can open it. */
export type Step = string | { do: string; at: Targets; panel?: "left" | "right" };

export const stepText = (s: Step) => (typeof s === "string" ? s : s.do);

export interface TutorialStep {
  id: string;
  chapter: string;
  title: string;
  /** What this part of the app is. */
  intro?: string;
  /** What to do, in order. */
  steps?: Step[];
  /** What you should see afterwards. */
  expect?: string;
  /** Rules and limits. */
  notes?: string[];
  /** The tab the guide switches to when this page opens. */
  tab?: Tab;
  /** Side panels or the bottom dock to open. */
  open?: "left" | "right" | "sides" | "dock";
  /** What to outline when the current step names nothing of its own. */
  target?: Targets;
}

// things used on many pages
const UNDO = 'button[aria-label="Undo"]';
const LOAD = '[data-tour="load-btn"]';
const CANVAS = '[data-tour="canvas"]';
const PLAYGROUND = ".playground";
const API = ".status-pill:has(.status-dot.ok), .status-pill:has(.status-dot.err)";
const card = (title: string): Target => ({ text: title, up: ".card" });
const tab = (name: string): Target => ({ text: name, within: '[data-tour="mode-switcher"]' });
const details = (summary: string): Target => ({ text: summary, up: "details" });
const BRANCHES = card("Delta Branches");
// in the Blocks view: the switches under ⚙, and a part you added (its row starts with a green name)
const SWITCHES = '.block-part:has([aria-label$=" activation"])';
const ADDED = ".blocks-list .block-part:has(.badge.green)";

export const TUTORIAL: TutorialStep[] = [
  // ------------------------------------------------------------------ start
  {
    id: "welcome",
    chapter: "Start here",
    title: "What this app does",
    intro:
      "You load a small AI model, look inside it, change it, and see how its answers change. Everything runs on your computer. A change is always made to a copy in memory, never to the downloaded model file.",
    steps: [
      "The part of the screen being described stays bright and outlined; the rest is dimmed. Everything still works, so you can do each step while this card is open.",
      "On most pages “Next” moves the outline from step to step; the step it points at is shown in bold. Click any step to jump to it.",
      "Pick a page from the list at the top of this box to jump there.",
      "“–” shrinks the guide to a small button, to see the whole screen; click that button to bring it back. “×” closes it.",
      "To start it again: “Tutorial” at the top right, then “Run the walkthrough”. The same button opens the full documentation.",
    ],
    notes: [
      "Do the chapters in order the first time: later pages use the models loaded in earlier ones.",
      "Words in “quotes” are the exact labels of buttons and boxes.",
    ],
  },
  {
    id: "tabs",
    chapter: "Start here",
    title: "What each tab is for",
    intro:
      "The five tabs at the top are five ways of working with your models. Switching tab changes nothing; the models you loaded stay loaded.",
    target: '[data-tour="mode-switcher"]',
    steps: [
      { do: "“Model” (key 1): see one model's layers, neurons and weights, give it inputs, and change it directly. You will spend most of your time here.", at: tab("Model") },
      { do: "“Tracer” (key 2): find out why the model gives its answer: which neurons react, which layer decides it, and how to push it another way.", at: tab("Tracer") },
      { do: "“Code” (key 3): the same model as PyTorch code. Edit it as text, run scripts of your changes, time calculations, and export your edited model as a program.", at: tab("Code") },
      { do: "“Graph” (key 4): join several models so one feeds the next, run them together, and see how a change in one spreads to the others.", at: tab("Graph") },
      { do: "“Bridge” (key 5): combine two models of the same shape into one (merging).", at: tab("Bridge") },
    ],
    notes: [
      "Model, Tracer and Code work on the model selected in the left panel. Graph and Bridge work on several models at once.",
      "Tracer only measures, unless you press one of its buttons that mutes or steers.",
    ],
  },
  {
    id: "screen",
    chapter: "Start here",
    title: "Around the screen",
    open: "sides",
    steps: [
      { do: "“API” with a green dot: the backend is running. If it says “Offline”, nothing will load.", at: API },
      { do: "↶ undoes the last change to a model (also Ctrl+Z).", at: UNDO },
      { do: "This button switches between dark and light colours.", at: 'button[title^="Switch to"]' },
      { do: "“Tutorial” opens this walkthrough or the documentation. ? lists the keyboard shortcuts.", at: { text: "Tutorial", within: ".topbar" } },
      { do: "“Load” adds a model.", at: LOAD },
      { do: "Left panel: the models you loaded, saved versions of them (“Delta Branches”), saved sets of muted neurons and saved graph setups.", at: '[data-tour="left-sidebar"]', panel: "left" },
      { do: "Right panel, “Inspector & Surgery”: tools for changing the layer selected in the middle.", at: '[data-tour="right-inspector"]', panel: "right" },
      { do: "Bottom bar: “Script” (your changes written as code) and “Diff Lab” (what they did to the answers). Click the bar to open or close it.", at: '[data-tour="bottom-dock"]' },
      "Ctrl+\\ hides or shows both side panels, for more room in the middle.",
    ],
  },
  {
    id: "load",
    chapter: "Start here",
    title: "Load your first model",
    tab: "single",
    target: LOAD,
    steps: [
      { do: "Click “Load” at the top right.", at: LOAD },
      "Leave “Source Type” on “Built-in”.",
      "In “Catalog Model” choose “XOR Toy MLP”. Leave the other boxes as they are.",
      "Click “Load Model”.",
    ],
    expect:
      "A message “Loaded 'xor_mlp' …”, and three boxes joined by arrows: fc1, fc2, fc3. Each box is a layer of the network.",
    notes: [
      "While the Load window is open, the outline moves onto it.",
      "XOR takes two inputs, each 0 or 1, and should answer 1 only when exactly one of them is 1.",
      "Loaded models are forgotten when the backend restarts; load them again.",
    ],
  },
  {
    id: "safety",
    chapter: "Start here",
    title: "Undo and branches: how to get back",
    tab: "single",
    open: "left",
    target: BRANCHES,
    steps: [
      { do: "Before changing anything: under “Delta Branches”, type start in “new-branch-name” and click “Commit”.", at: BRANCHES, panel: "left" },
      { do: "After any change, ↶ at the top (or Ctrl+Z) takes back one step.", at: UNDO },
      { do: "To return to a saved state, click its name under “Delta Branches”.", at: BRANCHES, panel: "left" },
    ],
    expect: "A branch called start in the list, marked “HEAD”.",
    notes: [
      "Undo keeps as many steps as fit in memory: up to 10, about 4 for GPT-2, fewer when the computer is short of memory. Commit a branch before experimenting.",
      "Changes made since your last commit are lost when you switch branches.",
    ],
  },

  // ------------------------------------------------------------------ looking
  {
    id: "run",
    chapter: "Look inside",
    title: "Give the model an input",
    tab: "single",
    target: PLAYGROUND,
    steps: [
      { do: "Press “0 · Macro”, then “Layers”, in the bar above the drawing.", at: { text: "Layers", within: ".zoom-bar" } },
      { do: "Find the “Try an input” bar. In “samples…” choose [0, 1].", at: '[aria-label="Pick a sample input"]' },
      { do: "Then choose [1, 1].", at: '[aria-label="Pick a sample input"]' },
      { do: "You can also type your own numbers, separated by commas, and click “Run”.", at: PLAYGROUND },
    ],
    expect:
      "A coloured label with the model's answer and how sure it is. The answer for [0, 1] differs from the one for [1, 1]. Each layer box also shows “fired”: how strongly it reacted.",
  },
  {
    id: "zoom",
    chapter: "Look inside",
    title: "Zoom into a layer's numbers",
    tab: "single",
    target: ".zoom-bar",
    steps: [
      { do: "Double-click the fc1 box (or press “1 · Heatmap”).", at: { text: "1 · Heatmap" } },
      { do: "Hover a coloured square to read its value.", at: [".heatmap-canvas", CANVAS] },
      { do: "Press “2 · Neuron / Edge” to see every number in a table.", at: { text: "2 · Neuron / Edge" } },
      { do: "Press “0 · Macro” to return to the boxes.", at: { text: "0 · Macro" } },
    ],
    expect:
      "“Heatmap” shows one square per weight, with statistics beside it. The table has one row per neuron: its bias, then one weight per input.",
    notes: [
      "A weight is the strength of one connection. A bias is a number added to a neuron.",
      "In the table, use “out_start”, “in_start” and “window” to reach other rows and columns of a big layer.",
    ],
  },
  {
    id: "edit-number",
    chapter: "Change a small model",
    title: "Edit, mute or zero one weight",
    tab: "single",
    open: "right",
    target: card("Direct Parameter & Edge"),
    steps: [
      { do: "Press “2 · Neuron / Edge” and choose fc1 in the layer list next to it.", at: ".zoom-bar select" },
      { do: "Click any weight in the table.", at: [`${CANVAS} .matrix-table`, CANVAS] },
      { do: "In the right panel, under “Direct Parameter & Edge”, type 5 and click “Set”.", at: card("Direct Parameter & Edge"), panel: "right" },
      { do: "Or click “Soft Mute” (ignore it, reversible), “Hard Zero” (make it 0) or “Restore” (original value).", at: card("Direct Parameter & Edge"), panel: "right" },
      { do: "Press ↶ when you are done.", at: UNDO },
    ],
    expect: "The number changes in the table. With “auto-eval” ticked, “Diff Lab” at the bottom shows what it did to the answers.",
  },
  {
    id: "dormancy",
    chapter: "Change a small model",
    title: "Switch whole neurons off",
    tab: "single",
    open: "right",
    target: card("Manual Dormancy"),
    steps: [
      { do: "Select fc1 in the layer list.", at: ".zoom-bar select" },
      { do: "Under “Manual Dormancy” choose a mode, and type neuron numbers in “Neuron selector”, such as 0, 2 or 4-5.", at: card("Manual Dormancy"), panel: "right" },
      { do: "Click “Apply …”. Press ↶ to undo.", at: [{ text: "Apply *" }, card("Manual Dormancy")], panel: "right" },
      { do: "“Scan Layer (No Mutation)” under “Suggest Candidates” lists the neurons that matter least. It changes nothing; “Copy IDs to Selector” fills the box for you.", at: card("Suggest Candidates"), panel: "right" },
    ],
    expect: "The fc1 box (under “0 · Macro”) shows a badge counting the muted or zeroed neurons.",
    notes: [
      "“soft_mute” hides the neuron and can be restored. “hard_zero” sets its numbers to 0. “active” restores it from the original. “physical_slice” really removes it, making the layer smaller (Linear layers only).",
      "“Solo Mode” does the opposite: keeps only the neurons you list and switches the rest off.",
      "To remember a set of soft mutes, save it under “Dormancy Presets” in the left panel.",
    ],
  },
  {
    id: "precision",
    chapter: "Change a small model",
    title: "Lower the precision; add skip connections",
    tab: "single",
    open: "right",
    target: card("Layer Precision & Code"),
    steps: [
      { do: "With fc1 selected, under “Layer Precision & Code” click “INT4”. The layer now stores rougher numbers. Click “FP32” to restore.", at: card("Layer Precision & Code"), panel: "right" },
      { do: "Under “Skip Connections” pick fc1 → fc2 (or another pair), leave “direct”, and click “Add Skip Wire”.", at: card("Skip Connections"), panel: "right" },
      { do: "Under “0 · Macro”, “Layers”, click the dashed wire and move “Strength” away from 0.", at: [".wire-pop", CANVAS] },
      { do: "Click “Delete wire” when done.", at: [".wire-pop", CANVAS] },
    ],
    expect: "A dashed purple wire. At strength 0 it changes nothing; as you raise it, the earlier layer's output is added to the later one.",
    notes: [
      "“direct” needs both layers to give the same number of values; “projected” works for any sizes and starts doing nothing.",
      "You can also drag from the dot on top of one box to the dot on top of a later box. Wires only run forwards.",
    ],
  },
  {
    id: "arrows",
    chapter: "Change a small model",
    title: "Change an arrow between layers",
    tab: "single",
    target: CANVAS,
    steps: [
      { do: "Press “0 · Macro”, then “Layers”, and click the arrow from fc1 to fc2.", at: [".arrow-panel", ".react-flow__edge", CANVAS] },
      { do: "Drag “Strength” (×0 to ×3) and let go.", at: [".arrow-panel", CANVAS] },
      { do: "Drag “Cut weakest” to ignore that share of the smallest weights.", at: [".arrow-panel", CANVAS] },
      { do: "Try “Cut” (nothing passes) then “Reconnect”; “Bypass fc2” (values skip its weights) then “Stop bypassing”. “Reset” restores the arrow.", at: [".arrow-panel", CANVAS] },
      { do: "In the small wiring picture, click one line, then “Set”, “Mute” or “Restore” it.", at: [".arrow-panel", CANVAS] },
    ],
    expect: "Run an input first and the panel shows the answer change as you move the sliders.",
    notes: [
      "An arrow stands for the input weights of the layer it points to. These controls work only before Linear layers.",
      "A label on the arrow (×2, cut, bypass) shows it has been changed.",
    ],
  },
  {
    id: "insert",
    chapter: "Change a small model",
    title: "Add a whole layer",
    tab: "single",
    target: CANVAS,
    steps: [
      { do: "Click the + in the middle of an arrow (or “+ Insert a layer here” in the arrow panel).", at: [".edge-plus", CANVAS] },
      { do: "Run an input: the answer is the same as before.", at: PLAYGROUND },
      { do: "Change the new layer's numbers like any other layer's, and watch the answer move.", at: ['.wf-node:has(.badge.green[title^="Added on an arrow"])', CANVAS] },
      { do: "To delete it, click an arrow next to it and press “Remove …”.", at: [".arrow-panel", CANVAS] },
    ],
    expect: "A new box marked “added”. It starts by passing values straight through.",
  },
  {
    id: "neurons",
    chapter: "Neurons",
    title: "See input and output neurons",
    tab: "single",
    target: CANVAS,
    steps: [
      { do: "Press “0 · Macro”, then “Neurons”.", at: { text: "Neurons", within: ".zoom-bar" } },
      { do: "Run an input in “Try an input” so values appear next to the circles.", at: PLAYGROUND },
      { do: "Hover a circle to show only its connections. The two-line headings say what each column is; “What do the headings mean?” explains them.", at: [".neuron-scroll > div", CANVAS] },
      { do: "Click a line to change that one weight.", at: [".neuron-scroll > div", CANVAS] },
    ],
    expect: "Inputs on the left, each layer's neurons in columns, outputs on the right. Orange lines push up, blue push down, thicker is stronger.",
    notes: ["Big layers show 16 neurons at a time: use ↑ ↓ under a column. With more than five columns, use “← earlier” and “later →”."],
  },
  {
    id: "inject",
    chapter: "Neurons",
    title: "Inject a value, read a value",
    tab: "single",
    target: CANVAS,
    steps: [
      { do: "Run an input first.", at: PLAYGROUND },
      { do: "Click a neuron in the fc1 or fc2 column (the input circles cannot be clicked: type inputs in the box instead).", at: [".neuron-scroll > div", CANVAS] },
      { do: "Under “Inject a value” choose “replace with” or “add”, type 5, and click “Inject”.", at: [".neuron-panel", CANVAS] },
      { do: "Click “Stop injecting …” to remove it.", at: [".neuron-panel", CANVAS] },
      { do: "Click “Read this neuron” to show its value next to the answer; click “Stop reading” to hide it.", at: [".neuron-panel", CANVAS] },
    ],
    expect: "The answer is recalculated at once. A red badge counts injected neurons.",
    notes: ["Injecting affects only the run in “Try an input”. The model itself is not changed."],
  },
  {
    id: "grow",
    chapter: "Neurons",
    title: "Add your own inputs, outputs and neurons",
    tab: "single",
    target: CANVAS,
    steps: [
      { do: "Under the columns, click “+ input”, “+ neuron” or “+ output”.", at: [".neuron-foot", CANVAS] },
      { do: "Click the new neuron's lines and “Set” a weight to give it an effect.", at: [".neuron-scroll > div", CANVAS] },
      { do: "Press ↶ to remove it again.", at: UNDO },
    ],
    expect: "A new circle joined by dashed lines: all its weights are 0, so answers do not change until you set one.",
    notes: [
      "A new output is shown as a plain number (“new output 1”) and is not part of the prediction.",
      "Only Linear layers can grow. Text models like GPT-2 cannot get neurons this way; see “MLP neurons” in the size chapter.",
    ],
  },
  {
    id: "cnn",
    chapter: "CNN and LSTM",
    title: "A picture model (CNN)",
    tab: "single",
    target: CANVAS,
    steps: [
      { do: "Click “Load”, choose “CNN: 8x8 pictures -> line / cross / square”, then “Load Model”.", at: LOAD },
      { do: "Press “Layers”. In “Try an input” click squares to draw, or pick from “samples…”.", at: [".pixel-grid", PLAYGROUND] },
    ],
    expect: "The guess updates with every square you click, and the conv1 and conv2 boxes show small pictures: what each filter saw.",
    notes: ["Convolution weights can be viewed but not edited one by one. Mute whole filters with “Manual Dormancy”."],
  },
  {
    id: "lstm",
    chapter: "CNN and LSTM",
    title: "Models with memory (LSTM, GRU)",
    tab: "single",
    target: CANVAS,
    steps: [
      { do: "Load “LSTM: remember the first of six 0/1 values” (or the GRU one).", at: LOAD },
      { do: "Pick a sample, then change its first number and click “Run”.", at: PLAYGROUND },
      { do: "Now change only a later number and run again.", at: PLAYGROUND },
    ],
    expect:
      "The model should answer with the first value, whatever comes later. The lstm box shows a grid: one row per unit, one column per step.",
    notes: ["LSTM and GRU weights are read-only. Mute whole units instead."],
  },

  // ------------------------------------------------------------------ language models
  {
    id: "gpt-load",
    chapter: "Language model surgery",
    title: "Load GPT-2",
    tab: "single",
    open: "left",
    target: LOAD,
    steps: [
      { do: "Click “Load”, choose “GPT-2 Small (~124M)”, then “Load Model”. The first time, it downloads about 500 MB. Choose “cuda” under “Device” if you have an NVIDIA graphics card.", at: LOAD },
      { do: "If the drawing shows layers instead, press “0 · Macro”, then “Blocks”.", at: { text: "Blocks", within: ".zoom-bar" } },
      { do: "Commit a branch called start in the left panel.", at: BRANCHES, panel: "left" },
    ],
    expect: "The “Blocks” view: a prompt box, and one row per block (0 to 11).",
    notes: [
      "A Transformer is a stack of blocks. Each block has attention (words looking at earlier words; split into “heads”) and an MLP (which works on each word by itself).",
      "GPT-2 keeps about 4 undo steps (fewer when memory is short).",
    ],
  },
  {
    id: "gpt-compare",
    chapter: "Language model surgery",
    title: "Compare the original and your version",
    tab: "single",
    target: ".blocks-view",
    steps: [
      { do: "Type a prompt, for example: The capital of France is", at: '.blocks-view [aria-label="Prompt"]' },
      { do: "Click “Compare text”.", at: { text: "Compare text" } },
    ],
    expect:
      "“Original:” and “Edited:” continuations (identical before you change anything), and likely next words with their chance, original → edited.",
    notes: ["Do this after every change on the following pages. Results are cleared when the model changes."],
  },
  {
    id: "gpt-heads",
    chapter: "Language model surgery",
    title: "Switch off heads and blocks",
    tab: "single",
    target: ".blocks-list",
    steps: [
      { do: "Click a numbered square in any block: that head is switched off (✕). Click again to restore.", at: ".block-row" },
      { do: "To halve or double it instead, first change “Clicking a head sets it to”.", at: { text: "Clicking a head sets it to*", up: "label" } },
      { do: "Click “skip” on a block to bypass the whole block; click “skipped” to bring it back.", at: { text: "skip", within: ".blocks-list" } },
      { do: "Type an expected next word in “answer” (e.g. Paris), then click “Importance scan”.", at: { text: "Importance scan" } },
    ],
    expect:
      "After the scan, heads and blocks are shaded. Orange: the answer needs it. Blue: the answer is stronger without it. Hover one for the figure.",
    notes: ["The scan tries every head and block one at a time, so it takes a little while. With “answer” empty it studies the model's own top next word."],
  },
  {
    id: "gpt-layout",
    chapter: "Language model surgery",
    title: "Move, copy and delete blocks",
    tab: "single",
    target: ".blocks-list",
    steps: [
      { do: "“↑” and “↓” swap a block with its neighbour.", at: ".block-move" },
      { do: "“⧉” inserts a copy right after it.", at: 'button[aria-label="Copy block 0"]' },
      { do: "“✕” deletes it.", at: 'button[aria-label="Delete block 0"]' },
      { do: "Click “Compare text” to see the effect, and ↶ to undo.", at: { text: "Compare text" } },
    ],
    expect: "The rows renumber; a number in brackets shows where the block originally was. A model may hold at most twice its original number of blocks.",
    notes: [
      "If it refuses, something is tied to block positions: LoRA training, neuron mutes, arrow controls, skip wires, steering, precision changes, muted weights or added layers. Remove those first.",
    ],
  },
  {
    id: "gpt-switches",
    chapter: "Language model surgery",
    title: "Switches inside a block",
    tab: "single",
    target: ".blocks-list",
    steps: [
      { do: "Click “⚙” on a block.", at: 'button[aria-label="Inside block 0"]' },
      { do: "Toggle “attention on”, “MLP on”, or a normalisation (“ln_1 on”, “ln_2 on”).", at: [SWITCHES, ".block-row"] },
      { do: "Change “activation” to relu, silu, tanh, gelu or none. “original” restores it.", at: ['[aria-label="Block 0 activation"]', SWITCHES, ".block-row"] },
    ],
    expect: "Switched-off parts are highlighted and stay listed under the block until you switch them back.",
    notes: [
      "Attention or MLP off removes only what that part adds; the rest of the block still passes through.",
      "Turning a normalisation off often breaks the text completely.",
    ],
  },
  {
    id: "gpt-add",
    chapter: "Language model surgery",
    title: "Add parts to a block",
    tab: "single",
    target: ".blocks-list",
    steps: [
      { do: "Open “+ add…” on a block.", at: '[aria-label="Add to block 0"]' },
      { do: "Choose “copy of this block”, “attention head”, “adapter”, “LSTM branch”, “GRU branch” or “16 more MLP neurons”.", at: '[aria-label="Add to block 0"]' },
      { do: "A new row appears with “Strength” (−2 to 2) and “Remove”.", at: [ADDED, ".blocks-list"] },
    ],
    expect:
      "Text is unchanged right after adding: copies, heads and adapters start empty, LSTM/GRU branches start at strength 0. Raise an LSTM or GRU strength and the text changes (it is untrained). The others change once trained.",
    notes: ["At most 8 added parts. An MLP can grow to at most twice its original size. Extra heads work on GPT-2 style models only."],
  },
  {
    id: "gpt-replace",
    chapter: "Language model surgery",
    title: "Put an LSTM or GRU in place of attention",
    tab: "single",
    target: ".blocks-view",
    steps: [
      { do: "On the last block, open “+ add…” and choose “LSTM instead of attention”.", at: ['[aria-label="Add to block 11"]', ".block-add"] },
      { do: "“Strength” 0 is the original, 1 is fully replaced. Move it to 1 and click “Compare text”: an untrained replacement does badly.", at: [{ text: "Learn to imitate", up: ".block-part" }, ".blocks-list"] },
      { do: "Open “Teach it with example sentences” and type a few sentences, one per line. (With none, the prompt is used.)", at: details("Teach it with example sentences") },
      { do: "Click “Learn to imitate”. “Stop” halts it.", at: [{ text: "Learn to imitate" }, details("Teach it with example sentences")] },
      { do: "Click “Compare text” again.", at: { text: "Compare text" } },
    ],
    expect:
      "An “error” percentage falling: 0% is a perfect copy, about 100% is no better than a constant. It stops at 2% or after 2000 steps, and the replacement is left switched in.",
    notes: [
      "It learns to copy only on your sentences. A good score does not mean it copies attention on other text.",
      "You can replace the MLP the same way. One replacement per spot in a block.",
    ],
  },
  {
    id: "gpt-code",
    chapter: "Language model surgery",
    title: "Write your own part in PyTorch",
    tab: "single",
    target: ".blocks-view",
    steps: [
      { do: "Open “Write your own part”. An example is already filled in.", at: details("Write your own part") },
      { do: "Choose where it goes: “instead of attention”, “instead of the MLP” or “as an extra side branch”, and which block.", at: ['[aria-label="Where it goes"]', details("Write your own part")] },
      { do: "Click “Add my part”, then raise its “Strength” in the block's new row.", at: [{ text: "Add my part" }, details("Write your own part")] },
    ],
    expect: "Your part in the block. Errors in the code are shown as a message and nothing changes. A warning appears if your part lets a word see later words.",
    notes: [
      "The class must be called Part, take the width in __init__, and return the same shape it receives: (batch, words, width).",
      "Only torch and maths imports are allowed. This is a filter, not a sealed box: run only code you trust.",
    ],
  },
  {
    id: "gpt-size",
    chapter: "Language model surgery",
    title: "Change the model's size",
    tab: "single",
    open: "left",
    target: ".blocks-view",
    steps: [
      { do: "Select gpt2 under “Loaded Models”.", at: card("Loaded Models"), panel: "left" },
      { do: "Click start under “Delta Branches”: size changes need an unedited model.", at: BRANCHES, panel: "left" },
      { do: "Open “Change the model's size”.", at: details("Change the model's size") },
      { do: "Change “context length (tokens)”, “width (hidden size)”, “attention heads” or “MLP neurons”, and/or type new words separated by commas.", at: details("Change the model's size") },
      { do: "Click “Rebuild”.", at: [{ text: "Rebuild" }, details("Change the model's size")] },
    ],
    expect:
      "A longer context, more MLP neurons or new words leave the text as it was. A new width or head count turns it into nonsense until retrained, which is not practical on this computer.",
    notes: [
      "Allowed: context 32 to four times the original; width 8 to double; heads 1 to 64; MLP 4 to double. The width must divide evenly by the number of heads.",
      "Only moved blocks and changed facts may be present. Remove switches, added parts, mutes and widened layers first.",
      "New words and positions are untrained. ↶ brings the old model back.",
    ],
  },
  {
    id: "gpt-fact",
    chapter: "Language model surgery",
    title: "Change a fact",
    tab: "single",
    target: ".blocks-view",
    steps: [
      { do: "Prompt: The Eiffel Tower is located in the city of", at: '.blocks-view [aria-label="Prompt"]' },
      { do: "Answer box: Rome", at: '[aria-label="Answer"]' },
      { do: "Subject box: The Eiffel Tower. The edit keys on the subject, so sentences about other things are less likely to change.", at: '[aria-label="Subject"]' },
      { do: "Optional: open “Check sentences and rewordings” and add rewordings such as “To see the Eiffel Tower, tourists travel to” (measured), and under “Also train on” a phrasing such as “The Eiffel Tower stands in the city of” so the fact carries over.", at: details("Check sentences and rewordings") },
      { do: "Click “Change fact”, wait, then click “Compare text”.", at: { text: "Change fact" } },
    ],
    expect: "A card with the answer's chance before and after, any warnings, the same sentence about other subjects (green: unchanged), your rewordings (green: changed too) and the held-out check sentences.",
    notes: [
      "Read the warnings. If the new answer also appears for other subjects, the edit is not about your subject alone.",
      "The six control sentences are held in place on purpose, so they cannot show side effects; the check sentences can.",
    ],
  },
  {
    id: "gpt-teach",
    chapter: "Language model surgery",
    title: "Teach it with sentences",
    tab: "single",
    target: details("Teach it with example sentences"),
    steps: [
      { do: "Open “Teach it with example sentences”.", at: details("Teach it with example sentences") },
      { do: "Write 1 to 50 sentences, one per line, exactly as the model should say them.", at: ['[aria-label="Example sentences"]', details("Teach it with example sentences")] },
      { do: "Optional: in the box below, write test sentences it should also get right but never trains on.", at: ['[aria-label="Test sentences"]', details("Teach it with example sentences")] },
      { do: "Choose “train small add-on weights (LoRA)” and 20, 60 or 200 steps.", at: ['[aria-label="What to train"]', details("Teach it with example sentences")] },
      { do: "Click “Train” (“Stop” halts it). Then “Compare text” with the start of one of your sentences.", at: [{ text: "Train" }, details("Teach it with example sentences")] },
    ],
    expect: "A falling “loss” (lower is better), the loss on your test sentences, and how much the check sentences moved. A LoRA row appears with a strength slider; 0 turns the lesson off.",
    notes: [
      "The loss on the training sentences shows memorising; the loss on the test sentences shows learning.",
      "“train the parts added below” trains the parts you added instead of LoRA.",
      "The model's own weights are not changed. Without a graphics card only small models are practical.",
    ],
  },

  // ------------------------------------------------------------------ tracer
  {
    id: "trace",
    chapter: "Tracer: why it answers",
    title: "Which neurons react",
    tab: "tracer",
    open: "left",
    target: ".center-stage",
    steps: [
      { do: "Select the xor_mlp model in the left panel. The “Tracer” tab stays open.", at: card("Loaded Models"), panel: "left" },
      { do: "On “1 · Activations” click “Run Trace”.", at: { text: "Run Trace" } },
      { do: "Click a row of the table to see that input's strongest neurons below it.", at: [card("Activation Heatmap*"), ".center-stage"] },
      { do: "“Soft-Mute” next to a neuron switches it off.", at: [".tracer-split", ".center-stage"] },
      { do: "Open “2 · Flow & Lens” to see what the input influenced and how the answer forms layer by layer.", at: { text: "2 · Flow & Lens" } },
    ],
    expect: "A coloured table: inputs (or words) down, neurons across. Blue is positive, red negative.",
    notes: ["For a language model, type text in “Prompt override” to trace your own sentence."],
  },
  {
    id: "patch",
    chapter: "Tracer: why it answers",
    title: "Causal patching and steering",
    tab: "tracer",
    target: ".center-stage",
    steps: [
      { do: "“3 · Causal Patch”: give a clean and a corrupted input (sample numbers, or two prompts with the same number of words, like “…France is” and “…Poland is”), and for a language model the two answers (Paris, Warsaw). Add more pairs for an average. Then “Run Layer + Neuron Sweep”. High “recovery” means that layer carries the difference.", at: { text: "3 · Causal Patch" } },
      { do: "“4 · Contrast & Steer”: on xor_mlp first choose fc2 in the layer list (fc1 cannot tell XOR's two groups apart, so attaching there is refused). Click “Run Contrastive Scan” (language models: first list target and retain prompts). Then choose “α” and “Attach Steering Vector” to push the model that way.", at: { text: "4 · Contrast & Steer" } },
      { do: "Remove steering with the bin icon or “Clear All”.", at: [{ text: "Clear All" }, ".center-stage"] },
    ],
    notes: ["Steering stays on until you remove it, and it affects every later answer."],
  },
  {
    id: "sae",
    chapter: "Tracer: why it answers",
    title: "Features, circuits, comparison, reports",
    tab: "tracer",
    target: ".center-stage",
    steps: [
      { do: "“5 · SAE & Circuit”: “Train SAE” splits a layer's activity into recurring features (it says when it had too few samples); “Discover Circuit” lists the connections that matter most and compares them with a random set of the same size.", at: { text: "5 · SAE & Circuit" } },
      { do: "“6 · Compare & Report”: pick a second loaded model and “Compare”, or “Generate & Save” a report and “Download .md”.", at: { text: "6 · Compare & Report" } },
    ],
    notes: [
      "These only measure; they do not change the model.",
      "A circuit only means something if it beats the random set, and ideally the held-out sentences too.",
    ],
  },

  // ------------------------------------------------------------------ code
  {
    id: "code-editor",
    chapter: "Code tab",
    title: "Edit the model as Python",
    tab: "code",
    target: ".center-stage",
    steps: [
      { do: "Select xor_mlp. On “nn.Module Editor”, change both hidden sizes (6) to 8, wherever they appear.", at: { text: "nn.Module Editor" } },
      { do: "Click “Dry-Run Validate”: it checks without changing anything.", at: { text: "Dry-Run Validate" } },
      { do: "Click “Apply Edit”.", at: { text: "Apply Edit" } },
      { do: "“Undo” here reverts the last code edit; “Reset Base” returns to the original.", at: { text: "Reset Base" } },
    ],
    expect: "“PASS” with a list of changed layers, then a message with the new parameter count. An edit that fails is rolled back.",
    notes: ["Full editing is for the small built-in models. For language models this shows generated source: use the “Blocks” view instead."],
  },
  {
    id: "code-tools",
    chapter: "Code tab",
    title: "Scripts, benchmarks and export",
    tab: "code",
    target: ".center-stage",
    steps: [
      { do: "“Script Sandbox”: “Load Current Session Script” shows your changes as code; “Run Sandboxed” runs it. Only session.* surgery calls are allowed.", at: { text: "Script Sandbox" } },
      { do: "“Custom Op Bench”: compare the speed of a calculation with PyTorch's own.", at: { text: "Custom Op Bench" } },
      { do: "“Export & Precision”: click “Export .zip”, then “Download”, to get your edited model as a standalone program.", at: { text: "Export & Precision" } },
    ],
    notes: ["An export contains the model definition, weights, infer.py and a README, so it runs without this app."],
  },

  // ------------------------------------------------------------------ graph and bridge
  {
    id: "graph",
    chapter: "Several models",
    title: "Wire models together",
    tab: "multi",
    target: ".graph-subbar",
    steps: [
      { do: "Click “Load 3-Model Demo”.", at: { text: "Load 3-Model Demo" } },
      { do: "Keep “Inputs JSON” as {\"in1\": [1.0, 0.0]} and click “Run Graph”.", at: { text: "Run Graph" } },
      { do: "Drag from one box to another to connect; drag onto empty space to add a node; + on an arrow inserts one; Delete removes the selection.", at: [".react-flow", ".center-stage"] },
      { do: "After editing, click “Save Draft” before running.", at: [{ text: "Save Draft*" }, ".graph-subbar"] },
      { do: "“Cascade Diff” shows which nodes drifted from their original behaviour.", at: { text: "Cascade Diff" } },
    ],
    expect: "Each box shows its output; hover an arrow to see the values passing along it.",
    notes: [
      "“Undo edit” (Ctrl+Z) here undoes graph edits only, not model changes. “Tidy up” arranges the boxes.",
      "Pin the whole setup under “Graph Snapshots” in the left panel.",
    ],
  },
  {
    id: "bridge",
    chapter: "Several models",
    title: "Merge two models into one",
    tab: "bridge",
    target: ".center-stage",
    steps: [
      { do: "With the 3-model demo loaded, set “Model A” to xor_a and “Model B” to xor_b.", at: card("Pair Selection*") },
      { do: "Click “Scan Strategies” to see what is possible.", at: { text: "Scan Strategies" } },
      { do: "Pick a “Merge Method” and click “Merge Models”.", at: { text: "Merge Models" } },
    ],
    expect: "A new model in the left panel, and a report under “Last Merge Report”.",
    notes: ["Merging needs models with the same shape. For different shapes, the adapter benchmark below only measures how well a connector can be trained."],
  },

  // ------------------------------------------------------------------ end
  {
    id: "stuck",
    chapter: "Help",
    title: "If something goes wrong",
    steps: [
      "A red message says why something was refused. Click it to dismiss.",
      { do: "Model gives nonsense: press ↶, or click your start branch in the left panel.", at: UNDO },
      { do: "“Offline” at the top: the backend is not running. Start it, then reload the page.", at: API },
      { do: "No models listed after a restart: load them again, then click your branch.", at: LOAD },
      "A button is greyed out: hover it, or check that its box is filled in and no training is running.",
    ],
  },
];
