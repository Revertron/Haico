// Run by page.rs for a step that view_page does in a page: finds what `target` names (a CSS selector,
// or the text of something to click) and gets it ready. Gives the point to use the mouse at, whether
// there is still something to type, or the problem, in words for the model.
(kind, target, text) => {
  const visible = e => {
    const r = e.getBoundingClientRect();
    return r.width >= 1 && r.height >= 1 && getComputedStyle(e).visibility !== "hidden";
  };
  const name = e =>
    e.localName + (e.id ? "#" + e.id : [...e.classList].slice(0, 2).map(c => "." + c).join(""));
  const plain = s => (s || "").replace(/\s+/g, " ").trim().toLowerCase();

  let found = [];
  if (target !== null) {
    try {
      found = [...document.querySelectorAll(target)];
    } catch {
      // Not a selector, so a text.
    }
    if (!found.length) {
      const says = e => [e.innerText, e.value, e.getAttribute("aria-label"), e.placeholder].some(s => plain(s) === plain(target));
      found = [...document.querySelectorAll("button, a, summary, label, input, textarea, select, [role], [onclick]")].filter(says);
    }
    if (!found.length) return { problem: `nothing matches ${target}` };
    if (!found.some(visible)) return { problem: `${target} is not visible` };
  }
  const e = target === null ? document.activeElement : found.find(visible);
  if (kind === "wait") return {};
  if (kind === "scroll") {
    e.scrollIntoView({ block: "start", behavior: "instant" });
    return {};
  }

  if (kind === "type") {
    if (!e || e === document.body) return { problem: "no field has the focus; name one with into" };
    const is = target === null ? "what has the focus" : target;
    if (e.disabled || e.readOnly) return { problem: `${is} is ${e.disabled ? "disabled" : "read-only"}` };
    e.scrollIntoView({ block: "center", behavior: "instant" });
    e.focus();
    const changed = () => ["input", "change"].forEach(t => e.dispatchEvent(new Event(t, { bubbles: true })));
    if (e.localName === "select") {
      const option = [...e.options].find(o => plain(o.text) === plain(text) || o.value === text);
      if (!option) return { problem: `${is} has no option ${text}` };
      e.value = option.value;
      changed();
      return {};
    }
    if (e.localName === "input" && /^(checkbox|radio|button|submit|reset|file|image)$/.test(e.type)) {
      return { problem: `${is} is a ${e.type} input, which nothing can be typed into` };
    }
    // Those have an editor of their own in the browser, each with other keys.
    if (e.localName === "input" && /^(date|time|datetime-local|month|week|color|range)$/.test(e.type)) {
      // Past the setter a framework may have put on the element, which would take it for no change.
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(e, text);
      if (e.value !== text) return { problem: `${is} is a ${e.type} input and doesn't take ${text}` };
      changed();
      return {};
    }
    if (e.isContentEditable) getSelection().selectAllChildren(e);
    else if (e.localName === "input" || e.localName === "textarea") e.select();
    else return { problem: `${is} is ${name(e)}, which nothing can be typed into` };
    return { type: true };
  }

  // The mouse goes to where a user would point: the first line of a link that has several.
  e.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
  if (kind === "click" && e.disabled) return { problem: `${target} is disabled` };
  const r = [...e.getClientRects()].find(r => r.width >= 1 && r.height >= 1) || e.getBoundingClientRect();
  const [x, y] = [r.left + r.width / 2, r.top + r.height / 2];
  const hit = document.elementFromPoint(x, y);
  if (!hit) return { problem: `${target} is outside the window even once scrolled to` };
  const label = hit.closest("label");
  if (!e.contains(hit) && !hit.contains(e) && !(label && label.control === e)) {
    return { problem: `${target} is covered by ${name(hit)}, so a user can't reach it` };
  }
  return { x, y };
}
