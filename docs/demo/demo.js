/* Illustrative replay of Figure 2, not a recorded inference or a model endpoint. */
(() => {
  "use strict";
  const stages = [
    {
      type: "SEARCH", icon: "⌕", heading: "Find the relevant page",
      description: "Retrieve a page about enterprise BI complexity from the document.",
      tag: "Retrieved page", caption: "A relevant page becomes available to the agent.",
      principle: "The policy chooses a specific query to acquire page-level evidence.",
      decision: {think: "Find the chart containing the two reasons.", action: "search", arguments: {query: "Enterprise BI complexity chart reasons percentages"}, answer: null}
    },
    {
      type: "CROP", icon: "⌗", heading: "Focus on the chart region",
      description: "Select a region on the exposed page to inspect the relevant bars and labels.",
      tag: "Local evidence", caption: "Local actions operate only on already exposed evidence.",
      principle: "Evidence gating keeps each local operation tied to a known image.",
      decision: {think: "Inspect the chart region for the two labels.", action: "crop", arguments: {image_id: "image_02", region: [0.05, 0.30, 0.95, 0.78]}, answer: null}
    },
    {
      type: "OCR", icon: "T", heading: "Read the exact percentages",
      description: "Extract the labels and values from the selected visual evidence.",
      tag: "Readable evidence", caption: "The relevant values are 32% and 29%.",
      principle: "Visual inspection is followed by exact text extraction when needed.",
      decision: {think: "Read the two labels and their percentages.", action: "ocr", arguments: {image_id: "image_03", region: [0, 0, 1, 1]}, answer: null}
    },
    {
      type: "ANSWER", icon: "✓", heading: "Answer with the evidence",
      description: "Compare the two extracted percentages and return the lower one.",
      tag: "Evidence → answer", caption: "From a full page to the specific evidence needed to answer.",
      principle: "The answer action terminates the interaction.",
      decision: {think: "29% is lower than 32%.", action: "answer", arguments: {}, answer: "Take too long to get results"}
    }
  ];
  const params = new URLSearchParams(window.location.search);
  const byId = id => document.getElementById(id);
  let current = Math.max(0, Math.min(3, Number.parseInt(params.get("step") || "0", 10) || 0));
  let timer = null;
  let playing = false;

  function render() {
    const s = stages[current];
    document.body.dataset.step = String(current);
    for (const [id, value] of Object.entries({actionType:s.type,actionIcon:s.icon,actionHeading:s.heading,actionDescription:s.description,evidenceTag:s.tag,evidenceCaption:s.caption,principle:s.principle,stepCount:`${current + 1} / 4`})) byId(id).textContent = value;
    // Compact coordinate arrays preserve readability without changing the action.
    byId("actionCode").textContent = "{\n" + Object.entries(s.decision).map(([key, value]) => "  " + JSON.stringify(key) + ": " + JSON.stringify(value)).join(",\n") + "\n}";
    byId("reading").hidden = current !== 2;
    byId("answer").hidden = current !== 3;
    document.querySelectorAll("[data-step]").forEach(button => {
      if (button === document.body) return;
      const index = Number(button.dataset.step);
      if (index === current) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
      button.dataset.complete = String(index < current);
    });
    byId("play").textContent = playing ? "Pause" : "Play";
    byId("play").setAttribute("aria-label", playing ? "Pause walkthrough" : "Play walkthrough");
  }
  function schedule() {
    clearTimeout(timer);
    if (playing) timer = setTimeout(() => {current = (current + 1) % 4; render(); schedule();}, current === 3 ? 5600 : 4000);
  }
  function select(index) {current = (index + 4) % 4; playing = false; clearTimeout(timer); render();}
  document.querySelectorAll("button[data-step]").forEach(button => button.addEventListener("click", () => select(Number(button.dataset.step))));
  byId("previous").addEventListener("click", () => select(current - 1));
  byId("next").addEventListener("click", () => select(current + 1));
  byId("play").addEventListener("click", () => {playing = !playing; render(); schedule();});
  document.addEventListener("keydown", event => {
    if (event.target.closest("button,a,pre,input,textarea")) return;
    if (event.key === "ArrowRight") {event.preventDefault(); select(current + 1);}
    if (event.key === "ArrowLeft") {event.preventDefault(); select(current - 1);}
    if (event.code === "Space") {event.preventDefault(); byId("play").click();}
  });
  document.addEventListener("visibilitychange", () => {if (document.hidden) clearTimeout(timer); else schedule();});
  playing = params.get("autoplay") === "1" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  render();
  schedule();
})();
