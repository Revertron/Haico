// Run by page.rs in a page that view_page looks at: scrolls to a screen of the page, or of the
// element that `selector` names, and says what is there. `step` is 0 for the first screen, 1 for the
// one after what is shown now, and null to stay; `top` has the first screen be the page's own first,
// wherever the address's #hash has taken it.
(selector, step, top) => {
  const view = window.visualViewport;
  const html = document.documentElement;
  const root = document.scrollingElement || html;
  const ends = [html, document.body].filter(Boolean);
  const hides = (e, axis) => /hidden|clip/.test(getComputedStyle(e)["overflow" + axis]);
  const name = e =>
    e.localName + (e.id ? "#" + e.id : [...e.classList].slice(0, 2).map(c => "." + c).join(""));

  let shown = null, matches = 0;
  if (selector) {
    let found;
    try {
      found = [...document.querySelectorAll(selector)];
    } catch {
      return { problem: `${selector} is not a valid CSS selector` };
    }
    matches = found.length;
    shown = found.find(e => {
      const r = e.getBoundingClientRect();
      return r.width >= 1 && r.height >= 1 && getComputedStyle(e).visibility !== "hidden";
    });
    if (!shown) return { problem: matches ? `what ${selector} matches is not visible` : `nothing matches ${selector}` };
  }

  // What scrolls: the page, or, in one built like an app, a part of it that fills most of the window.
  const locked = ends.some(e => hides(e, "Y"));
  const scrolls = e => e === root
    ? !locked && root.scrollHeight > view.height + 1
    : /auto|scroll/.test(getComputedStyle(e).overflowY) && e.clientHeight > 0 && e.scrollHeight > e.clientHeight + 1;
  let box = root;
  if (shown) {
    for (let e = shown.parentElement; e; e = e.parentElement) if (scrolls(e)) { box = e; break; }
  } else if (!scrolls(root)) {
    const area = e => e.clientWidth * e.clientHeight;
    const parts = [...document.querySelectorAll("body, body *")].filter(e => scrolls(e) && area(e) >= view.width * view.height / 2);
    box = parts.sort((a, b) => area(b) - area(a))[0] || root;
  }
  const page = box === root ? view.height : box.clientHeight;

  // At once: with scroll-behavior: smooth the picture would be of somewhere on the way.
  if (step === 0 && shown) {
    const fits = shown.getBoundingClientRect().height <= page;
    shown.scrollIntoView({ block: fits ? "center" : "start", inline: "nearest", behavior: "instant" });
  } else if (step === 0 && top) {
    box.scrollTo({ top: 0, behavior: "instant" });
  } else if (step) {
    box.scrollBy({ top: page, behavior: "instant" });
  }

  const out = { title: document.title, url: location.href, page, matches, at: box.scrollTop, total: box.scrollHeight };
  out.seen = out.at + page;
  if (box !== root) out.inside = name(box);
  else if (!shown && locked && root.scrollHeight > view.height + 1) {
    Object.assign(out, { cut: root.scrollHeight, total: page, seen: page });
  }
  if (shown) {
    const r = shown.getBoundingClientRect();
    const frame = box === root ? { top: 0, bottom: view.height } : box.getBoundingClientRect();
    out.at = Math.max(0, frame.top - r.top);
    out.total = r.height;
    out.seen = frame.bottom - r.top;
    // A menu that opens behind what follows it is there, and has a size, and yet can't be seen.
    const hit = document.elementFromPoint((r.left + r.right) / 2, (Math.max(r.top, frame.top) + Math.min(r.bottom, frame.bottom)) / 2);
    if (hit && !shown.contains(hit) && !hit.contains(shown)) out.covered = name(hit);
    // In pixels of the screenshot: a phone zooms out on a page that is too wide for it.
    out.clip = [r.left - view.offsetLeft, Math.max(r.top, frame.top) - view.offsetTop, r.right - view.offsetLeft, Math.min(r.bottom, frame.bottom) - view.offsetTop]
      .map(n => n * view.scale);
  }

  // What makes the page scroll sideways: the outermost elements that reach past its right edge.
  const edge = html.clientWidth;
  out.wide = [];
  if (root.scrollWidth > edge + 1 && !ends.some(e => hides(e, "X"))) {
    const reaches = new Set();
    const contained = e => {
      for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) {
        if (getComputedStyle(p).overflowX !== "visible") return true;
      }
      return false;
    };
    for (const e of document.querySelectorAll("body *")) {
      const r = e.getBoundingClientRect();
      if (r.width > 0 && r.right + root.scrollLeft > edge + 1 && !contained(e)) reaches.add(e);
    }
    out.wide = [...reaches].filter(e => !reaches.has(e.parentElement))
      .map(e => `${name(e)} (to ${Math.round(e.getBoundingClientRect().right + root.scrollLeft)} px)`);
  }
  return out;
}
