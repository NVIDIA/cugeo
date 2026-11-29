// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
(() => {
  const scenes = [...document.querySelectorAll("main > .scene")];
  const controls = document.querySelector(".controls");
  const previous = document.querySelector("#previous");
  const next = document.querySelector("#next");
  const mode = document.querySelector("#mode");
  const position = document.querySelector("#position");
  if (!scenes.length || !controls || !previous || !next || !mode || !position) return;
  let index = 0;
  let presenting = true;
  function hashIndex() {
    if (!location.hash) return 0;
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { return -1; }
    const target = document.getElementById(id);
    return scenes.findIndex(scene => scene === target || scene.contains(target));
  }
  function render(focus) {
    document.body.classList.toggle("presenting", presenting);
    scenes.forEach((scene, i) => scene.classList.toggle("active", i === index));
    previous.disabled = index === 0;
    next.disabled = index === scenes.length - 1;
    mode.textContent = presenting ? "Read all sections" : "Present one section";
    mode.setAttribute("aria-pressed", String(!presenting));
    position.textContent = `${index + 1} / ${scenes.length}`;
    if (focus) {
      const heading = scenes[index].querySelector("h2");
      heading.focus({preventScroll: true});
      scenes[index].scrollIntoView({block: "start"});
    }
  }
  function go(i) {
    index = Math.max(0, Math.min(scenes.length - 1, i));
    const hash = "#" + scenes[index].id;
    if (location.hash !== hash) history.pushState(null, "", hash);
    render(true);
  }
  previous.addEventListener("click", () => go(index - 1));
  next.addEventListener("click", () => go(index + 1));
  mode.addEventListener("click", () => { presenting = !presenting; render(false); });
  document.addEventListener("keydown", event => {
    if (!presenting || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
        event.target.closest("a, button, input, textarea, select, summary, [contenteditable], .table-scroll, pre") ||
        window.getSelection()?.toString()) return;
    const moves = {ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: scenes.length - 1};
    if (Object.hasOwn(moves, event.key)) {
      event.preventDefault();
      go(moves[event.key]);
    }
  });
  function fromHash(event) {
    const found = hashIndex();
    if (found >= 0) index = found;
    render(found >= 0 && Boolean(event || location.hash));
  }
  window.addEventListener("hashchange", fromHash);
  window.addEventListener("popstate", fromHash);
  window.addEventListener("pageshow", () => fromHash());
  let printState;
  window.addEventListener("beforeprint", () => {
    printState = [...document.querySelectorAll("main details")].map(detail => [detail, detail.open]);
    printState.forEach(([detail]) => { detail.open = true; });
  });
  window.addEventListener("afterprint", () => {
    printState?.forEach(([detail, open]) => { detail.open = open; });
  });
  controls.hidden = false;
  fromHash();
})();
