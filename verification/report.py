"""Exercise the generated standalone report in Chrome at two viewport sizes."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def chrome(root, source, width, height, *args):
    command = [
        "google-chrome", "--headless", "--no-first-run", "--disable-gpu",
        "--disable-background-networking", "--hide-scrollbars",
        f"--user-data-dir={root / 'chrome'}", f"--window-size={width},{height}",
        *args, source.resolve().as_uri(),
    ]
    result = subprocess.run(command, capture_output=True, timeout=40)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1200:])
    return result.stdout.decode()


TEST = """
<script>
(() => {
  const rows = document.querySelectorAll(".entry");
  if (rows.length !== 6 || document.querySelector("#peak").textContent !== "0.4112") return;
  if (document.documentElement.scrollWidth > innerWidth) return;
  rows[1].click();
  if (document.querySelector("#selected").textContent !== "Dimension 3") return;
  if (!document.querySelector("#explain").textContent.includes("2 of 40")) return;
  document.querySelector("#only").click();
  if (document.querySelectorAll(".entry").length !== 1) return;
  if (document.querySelector("#selected").textContent !== "Dimension 1") return;
  if (document.querySelectorAll(".bin").length !== 6) return;
  if (document.querySelector(".entry").getAttribute("aria-pressed") !== "true") return;
  document.body.setAttribute("data-browser-check", "passed");
})();
</script>
"""


def main(binary, output):
    output = Path(output)
    output.mkdir(exist_ok=True)
    args = [binary, "compare", "examples/reference.jsonl", "examples/current.jsonl",
            "--config", "examples/config.json"]
    expected = subprocess.check_output(args)
    report = output / "drift-report.html"
    subprocess.run([*args, "--html", "--out", report], check=True)
    html = report.read_text(encoding="utf-8")
    embedded = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == json.loads(expected)
    (output / "drift-report.json").write_bytes(expected)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        probe = root / "probe.html"
        probe.write_text(html.replace("</body>", TEST + "</body>"), encoding="utf-8")
        for width, height in [(1440, 900), (390, 844)]:
            dom = chrome(root, probe, width, height, "--dump-dom")
            assert 'data-browser-check="passed"' in dom, f"failed browser check at {width}px"
        screenshot = output / "preview.png"
        chrome(root, report, 1440, 900, f"--screenshot={screenshot.resolve()}")
        assert screenshot.read_bytes().startswith(b"\x89PNG\r\n")
    print("PREVIEW JSON equality, dimension selection, filtering and both viewport checks passed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
