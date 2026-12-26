"""Browser checks for the UI. Needs both servers running; it unloads every model first.
    python .claude/skills/webapp-testing/scripts/with_server.py ... or, with servers up:
    .claude/webapp-venv/Scripts/python.exe verify_ui.py
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.request

from playwright.sync_api import sync_playwright

SHOTS = pathlib.Path(os.environ.get("WB_SHOTS") or tempfile.gettempdir())
failed = []
errors = []


TOKEN = os.environ.get("WB_TOKEN") or (pathlib.Path(os.environ.get("WB_WORKSPACE") or pathlib.Path(__file__).parent / "workspace")
                                       / ".token").read_text().strip()


def api(path, body=None, method=None):  # no body: GET
    req = urllib.request.Request("http://127.0.0.1:8000" + path, data=None if body is None else json.dumps(body).encode(), method=method,
                                 headers={"content-type": "application/json", "X-Workbench-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def check(name, ok, seen=""):
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok else f"  (saw: {seen!r})"))
    if not ok:
        failed.append(name)


def toast():
    page.wait_for_timeout(900)
    return " ".join(page.locator(".toast").all_inner_texts())


def side(name):
    page.locator("aside").get_by_text(name, exact=True).first.click()
    page.wait_for_timeout(800)


def tab(name):
    page.locator("header button", has_text=name).first.click()
    page.wait_for_timeout(600)


def current_tab():
    return page.locator("header .seg-btn.active, header [class*=mode] button.active, header nav button.active").first.inner_text().strip()


TINY_GPT2 = """
import sys
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
words = ["<eos>", "<unk>", "The", "capital", "of", "France", "is", "Paris"]
tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>").save_pretrained(sys.argv[1])
GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2, n_positions=64, eos_token_id=0,
                           bos_token_id=0)).save_pretrained(sys.argv[1])
"""

for old in api("/models")["models"]:  # start clean, so the checks can run again on the same backend
    api(f"/models/{old['model_id']}", method="DELETE")
api("/models/load", {"model_key": "xor_mlp", "model_id": "xor", "device": "cpu"})
api("/models/load", {"model_key": "mod_add_mlp", "model_id": "modadd", "device": "cpu"})
with sync_playwright() as p:
    page = p.chromium.launch().new_page(viewport={"width": 1440, "height": 900})
    page.set_default_timeout(6000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.add_init_script("localStorage.setItem('wb_tutorial_completed_v1','true')")
    page.goto("http://localhost:5173")
    page.wait_for_load_state("networkidle")
    side("xor")

    for bad in ("a, b", "1e999, 0"):
        page.locator(".playground-input").fill(bad)
        page.locator(".playground-input").press("Enter")
        msg = toast()
        check(f"input {bad!r} gets a readable message", "number" in msg.lower() and "[object" not in msg, msg)
    page.wait_for_timeout(4500)

    selector = page.locator("input[value='0, 2']").first.element_handle()
    selector.fill("")
    check("apply is disabled with no neurons chosen", not page.get_by_role("button", name=re.compile("^Apply ")).is_enabled())
    selector.fill("0, 2")

    page.get_by_role("button", name="Quick Eval", exact=True).click()
    page.wait_for_timeout(1500)
    badge = page.locator(".dock-bar .badge", has_text="Updated")
    check("eval shows for the model it ran on", badge.count() == 1)
    side("modadd")
    check("another model does not show that eval", badge.count() == 0)

    tab("Tracer")
    page.get_by_role("button", name=re.compile("Compare & Report")).click()
    page.locator(".center-stage select, main select").last.select_option("xor")
    page.get_by_role("button", name="Compare", exact=True).click()
    msg = toast()
    check("unrelated models are not reported as identical", "delta=0.0000" not in msg and "different shapes" in msg, msg)

    tab("Bridge")
    page.get_by_role("button", name=re.compile("Merge Models")).click()
    page.wait_for_timeout(1500)
    body = page.locator(".center-stage, main").first.inner_text()
    check("failed merge explains itself", "layer shapes differ" in body and "mismatched_keys" not in body,
          body[body.find("merge-compatible") - 30:][:160])

    opener = page.locator("header").get_by_role("button", name=re.compile("Load"))
    opener.click()
    page.wait_for_timeout(400)
    dialog = page.get_by_role("dialog")
    check("load window is a dialog that takes focus",
          dialog.count() == 1 and page.evaluate("!!document.activeElement.closest('[role=dialog]')"))
    page.locator(".modal-box strong").click()
    page.evaluate("document.activeElement.blur()")
    before = page.locator(".workflow-crumb").inner_text()
    page.keyboard.press("1")
    page.wait_for_timeout(300)
    check("number keys do not switch tabs behind the dialog", page.locator(".workflow-crumb").inner_text() == before,
          page.locator(".workflow-crumb").inner_text())
    page.keyboard.press("Escape")
    page.wait_for_timeout(300)
    check("Escape closes the load window", page.locator(".modal-box").count() == 0)

    tab("Model")
    row = page.locator("aside .item-row", has_text="xor_mlp").first
    row.locator(".item-row-main").focus()  # Tab reaches the select button inside the row
    page.keyboard.press("Enter")
    page.wait_for_timeout(900)
    check("a model can be chosen with the keyboard", "selected" in (row.get_attribute("class") or ""))

    page.get_by_role("button", name="Scan Layer (No Mutation)").click()
    page.wait_for_timeout(600)
    page.locator(".toast").click(timeout=2000)
    page.wait_for_timeout(300)
    check("a message can be clicked away", page.locator(".toast").count() == 0)
    api("/models/load", {"model_key": "xor_mlp", "model_id": "other", "device": "cpu"})
    tab("Graph")
    page.get_by_role("button", name="Load 3-Model Demo").click()
    page.wait_for_timeout(3000)
    page.locator("input[value*='in1']").first.fill('{"in1": [1]}')
    page.get_by_role("button", name="Run Graph").click()
    msg = toast()
    check("wrong-size graph input is explained", "input sizes" in msg, msg)

    api("/models/load", {"model_key": "cnn_shapes", "model_id": "shapes", "device": "cpu"})
    api("/models/load", {"model_key": "lstm_recall", "model_id": "recall", "device": "cpu"})
    page.reload()
    page.wait_for_load_state("networkidle")
    tab("Model")
    side("shapes")
    pixels = page.locator(".pixel-grid button")
    check("a picture model has an 8x8 pixel grid", pixels.count() == 64, pixels.count())
    pixels.nth(10).click()
    page.wait_for_timeout(1500)
    check("drawing runs the model and shows feature maps", page.locator(".react-flow .grid-pic").count() >= 12,
          page.locator(".react-flow .grid-pic").count())
    check("no precision buttons on a conv layer", page.get_by_role("button", name="INT8", exact=True).count() == 0)
    page.screenshot(path=str(SHOTS / "cnn.png"))
    page.get_by_role("button", name="Neurons", exact=True).click()
    page.wait_for_timeout(1200)
    check("conv inputs are called channels", page.get_by_text("Input channels").count() > 0)
    page.screenshot(path=str(SHOTS / "cnn_neurons.png"))
    page.get_by_role("button", name="Layers", exact=True).click()

    side("recall")
    page.locator(".playground-input").fill("1, 0, 0, 1, 0, 0")
    page.locator(".playground-input").press("Enter")
    page.wait_for_timeout(1500)
    check("a recurrent model shows units over time", page.locator(".react-flow .grid-pic").count() >= 1)
    page.screenshot(path=str(SHOTS / "lstm.png"))

    tiny = tempfile.mkdtemp(prefix="wb_tinygpt2_")
    root = pathlib.Path(__file__).resolve().parent
    subprocess.run([str(root / "backend/.venv/Scripts/python.exe"), "-c", TINY_GPT2, tiny], check=True, capture_output=True)
    api("/models/load", {"model_key": tiny, "model_id": "gpt", "device": "cpu", "source_type": "huggingface",
                         "local_files_only": True})
    page.reload()
    page.wait_for_load_state("networkidle")
    tab("Model")
    side("gpt")
    page.wait_for_timeout(1500)
    heads = page.locator(".head")
    check("a text model opens on its heads and blocks", heads.count() == 4, heads.count())
    heads.nth(1).click()
    page.wait_for_timeout(1500)
    check("clicking a head switches it off", heads.nth(1).get_attribute("aria-pressed") == "true")
    page.get_by_role("button", name="Importance scan").click()
    page.wait_for_timeout(2000)
    check("the scan reports what it looked for", page.get_by_text("Scanned for").count() == 1)
    page.get_by_role("button", name="Compare text").click()
    page.wait_for_timeout(2500)
    check("original and edited text are shown side by side", page.locator(".blocks-text").count() == 1)
    page.screenshot(path=str(SHOTS / "blocks.png"))
    page.get_by_role("button", name="Undo").click()
    page.wait_for_timeout(1500)
    check("undo restores the head", heads.nth(1).get_attribute("aria-pressed") == "false")

    page.get_by_label("Answer", exact=True).fill("Paris")
    page.get_by_role("button", name="Change fact").click()
    try:  # takes 5-10 s on a busy CPU
        page.get_by_text(re.compile("Held-out check sentences")).wait_for(timeout=30000)
    except Exception:
        pass
    check("changing a fact reports held-out sentences, not only the trained controls",
          page.get_by_text(re.compile("Held-out check sentences")).count() == 1)
    page.get_by_text("Teach it with example sentences").click()
    page.get_by_label("Example sentences").fill("The capital of France is Paris")
    page.get_by_label("Training steps").select_option("20")
    page.get_by_role("button", name="Train", exact=True).click()
    page.wait_for_timeout(6000)
    trained = page.get_by_text("20 of 20 steps").count()
    check("training shows progress and lists the add-on weights", trained == 1 and page.locator(".block-part").count() == 1,
          (trained, page.locator(".block-part").count()))
    page.screenshot(path=str(SHOTS / "teach.png"))
    page.locator(".block-part").get_by_role("button", name="Remove").click()
    page.wait_for_timeout(1500)
    page.get_by_label("Add to block 0").select_option("lstm")
    page.wait_for_timeout(2000)
    check("an added part is listed with a strength slider",
          page.locator(".block-part input[type=range]").count() == 1)
    page.get_by_label("Add to block 1").select_option("widen")
    page.wait_for_timeout(2000)
    widened = page.get_by_label("Add to block 1").inner_text()
    check("widening the MLP shows the new size", "now 80" in widened, widened)
    page.screenshot(path=str(SHOTS / "parts.png"))
    page.locator(".block-part").get_by_role("button", name="Remove").click()
    page.wait_for_timeout(1500)
    check("an added part can be removed", page.locator(".block-part").count() == 0)

    rows = page.locator(".block-row")
    page.get_by_role("button", name="Copy block 0").click()
    try:
        rows.nth(2).wait_for(timeout=15000)
    except Exception:
        pass
    check("a block can be copied", rows.count() == 3, rows.count())
    page.get_by_role("button", name="Move block 2 up").click()
    page.wait_for_timeout(1500)
    moved = page.locator(".block-name").all_inner_texts()
    check("a moved block says where it came from", "(0)" in moved[2], moved)
    page.get_by_role("button", name="Delete block 2").click()
    page.wait_for_timeout(1500)
    check("a block can be deleted", rows.count() == 2, rows.count())
    page.screenshot(path=str(SHOTS / "layout.png"))
    page.get_by_role("button", name="Inside block 0").click()
    attention = page.get_by_role("button", name="attention on")
    attention.click()
    page.wait_for_timeout(1500)
    check("attention can be switched off alone", page.get_by_role("button", name="attention off").count() == 1)
    page.get_by_label("Block 0 activation").select_option("tanh")
    page.wait_for_timeout(1500)
    check("the activation can be changed", page.get_by_label("Block 0 activation").input_value() == "tanh")
    page.screenshot(path=str(SHOTS / "switches.png"))
    page.get_by_label("Add to block 1").select_option("replace:attn:gru")
    page.wait_for_timeout(2000)
    page.get_by_role("button", name="Learn to imitate").click()
    page.wait_for_timeout(8000)
    check("a replacement learns to imitate and shows the error", page.get_by_text(re.compile("after \\d+ steps")).count() == 1,
          page.locator(".block-part").all_inner_texts())
    page.get_by_text("Write your own part").click()
    page.get_by_label("Where it goes").select_option("mlp")
    page.get_by_role("button", name="Add my part").click()
    page.wait_for_timeout(2000)
    check("your own code becomes a part", page.get_by_text("your code instead of the MLP").count() >= 1, toast())
    page.screenshot(path=str(SHOTS / "replace.png"), full_page=True)
    page.get_by_label("Where it goes").select_option("beside")
    page.get_by_label("Part code").fill("import os")
    page.get_by_role("button", name="Add my part").click()
    message = toast()
    check("unsafe code is refused with a reason", "Disallowed" in message, message)
    for _ in range(8):
        page.locator(".block-part").get_by_role("button", name="Remove").first.click() \
            if page.locator(".block-part").get_by_role("button", name="Remove").count() else None
        page.wait_for_timeout(700)
    api("/models/load", {"model_key": tiny, "model_id": "gpt2size", "device": "cpu", "source_type": "huggingface",
                         "local_files_only": True})
    page.reload()
    page.wait_for_load_state("networkidle")
    tab("Model")
    side("gpt2size")
    page.wait_for_timeout(1500)
    page.get_by_text("Change the model's size").click()
    page.get_by_label("context length (tokens)").fill("128")
    page.get_by_label("New words").fill("Zorb")
    page.get_by_role("button", name="Rebuild").click()
    page.wait_for_timeout(2000)
    check("the model can be rebuilt with new sizes and words",
          page.get_by_text("including yours: Zorb").count() == 1
          and page.get_by_label("context length (tokens)").input_value() == "128", toast())
    page.screenshot(path=str(SHOTS / "size.png"))

    check("the status bar shows GPU memory", page.get_by_text(re.compile(r"GPU \d+\.\d/\d+\.\d GB")).count() == 1)
    with page.expect_download() as got:
        page.get_by_role("button", name="Download experiment log").click()
    log = pathlib.Path(got.value.path()).read_text(encoding="utf-8")
    check("the experiment log lists what was done", "blocks/fact" in log, log[:200])
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name="Unload modadd", exact=True).click()
    page.wait_for_timeout(1500)
    check("a model can be unloaded", page.get_by_role("button", name="Unload modadd", exact=True).count() == 0
          and "modadd" not in json.dumps(api("/models")))

    page.get_by_role("button", name=re.compile(r"^Tutorial$")).click()
    page.get_by_role("button", name=re.compile("Run the walkthrough")).click()
    card = page.locator(".tour-card")
    card.wait_for()
    page.wait_for_timeout(400)  # placed after it is drawn
    was = card.bounding_box()
    grip = page.locator(".tour-grip").bounding_box()
    page.mouse.move(grip["x"] + grip["width"] / 2, grip["y"] + grip["height"] / 2)
    page.mouse.down()
    page.mouse.move(grip["x"] - 200, grip["y"] + 100, steps=5)
    page.mouse.up()
    now = card.bounding_box()
    check("the tutorial card can be dragged off what it covers",
          was["x"] - now["x"] > 150 and now["y"] - was["y"] > 60, (was, now))  # page 1 starts centred, so room to move
    page.get_by_role("button", name="Close tutorial").click()

    page.set_viewport_size({"width": 1100, "height": 720})
    page.wait_for_timeout(500)
    if not page.locator("aside.pane").first.is_visible():
        page.locator('button[title^="Toggle Node Palette"]').click()
        page.wait_for_timeout(400)
    page.locator("aside .item-row-main", has_text="xor").first.click()
    page.wait_for_timeout(600)
    page.get_by_role("button", name="Neurons", exact=True).click()
    page.wait_for_timeout(1000)
    page.locator('[data-neuron^="fc1:"] circle').first.click(force=True)
    page.wait_for_timeout(600)
    panel = page.locator(".neuron-panel").bounding_box()
    right = max(b["x"] + b["width"] for b in (n.bounding_box() for n in page.locator("[data-neuron]").all()) if b)
    check("the neuron panel leaves the outputs visible", panel and right <= panel["x"], (right, panel))
    page.get_by_role("button", name="Layers", exact=True).click()

    page.set_viewport_size({"width": 600, "height": 800})
    page.evaluate("document.activeElement.blur()")
    page.locator("body").press("2")
    page.wait_for_timeout(700)
    right = page.get_by_role("button", name=re.compile("Compare & Report")).bounding_box()
    check("tracer sub-tabs fit a 600px window", right["x"] + right["width"] <= 600, right)
    page.locator('button[title^="Toggle Node Palette"]').click()
    page.wait_for_timeout(400)
    page.locator("aside .item-row-main", has_text="xor").first.click()
    page.wait_for_timeout(600)
    check("in a narrow window, picking a model closes the drawer over the canvas",
          not page.locator("aside.pane").first.is_visible())
    check("no page errors", not errors, errors[:3])

print("ALL UI CHECKS PASSED" if not failed else f"{len(failed)} UI CHECK(S) FAILED")
sys.exit(1 if failed else 0)
