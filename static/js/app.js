document.addEventListener("DOMContentLoaded", () => {
  const root = document.documentElement;

  /* ---- theme ---- */
  const setTheme = (t) => {
    root.setAttribute("data-theme", t);
    try { localStorage.setItem("theme", t); } catch (e) {}
  };
  const themeBtn = document.getElementById("themeBtn");
  if (themeBtn) themeBtn.addEventListener("click", () =>
    setTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark"));
  document.querySelectorAll("[data-set-theme]").forEach((b) =>
    b.addEventListener("click", () => setTheme(b.dataset.setTheme)));

  /* ---- mobile sidebar ---- */
  const sidebar = document.getElementById("sidebar");
  const scrim = document.getElementById("scrim");
  const toggleMenu = (open) => {
    sidebar.classList.toggle("open", open);
    scrim.classList.toggle("show", open);
    document.body.classList.toggle("no-scroll", open);
  };
  const menuBtn = document.getElementById("menuBtn");
  if (menuBtn) menuBtn.addEventListener("click", () => toggleMenu(!sidebar.classList.contains("open")));
  if (scrim) scrim.addEventListener("click", () => toggleMenu(false));
  // close the drawer after tapping a link, or with Esc
  if (sidebar) sidebar.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => toggleMenu(false)));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") toggleMenu(false); });

  /* ---- alerts dropdown ---- */
  const bellDrop = document.getElementById("bellDrop");
  const bellBtn = document.getElementById("bellBtn");
  if (bellBtn) bellBtn.addEventListener("click", (e) => { e.stopPropagation(); bellDrop.classList.toggle("open"); });
  document.addEventListener("click", (e) => {
    if (bellDrop && !bellDrop.contains(e.target)) bellDrop.classList.remove("open");
  });

  /* ---- smart search bar ---- */
  const form = document.getElementById("searchForm");
  const input = document.getElementById("globalSearch");
  if (form && input) {
    const box = document.getElementById("sbBox");
    const panel = document.getElementById("sbPanel");
    const kindField = document.getElementById("sbKind");
    const typeChip = document.getElementById("sbType");
    const clearBtn = document.getElementById("sbClear");
    const scanGroup = document.getElementById("sbScanGroup");
    const toolGroup = document.getElementById("sbToolGroup");
    const toolLabel = document.getElementById("sbToolLabel");
    const scanOpts = [...scanGroup.querySelectorAll(".sb-opt")];
    const toolOpts = [...toolGroup.querySelectorAll(".sb-opt")];
    const LABEL = { url: "Link", website: "Link", message: "Message", conversation: "Chat" };
    const URL_LIKE = /^(https?:\/\/\S+|www\.\S+|[\w-]+(\.[\w-]+)+(\/\S*)?)$/i;
    const CHAT_LINE = /^\s*[\w .'-]{1,24}:\s+\S/;
    let active = -1;

    // Same rule as guess_kind() in app.py, so the badge matches what the server would do.
    const guess = (q) => {
      if (URL_LIKE.test(q)) return "url";
      const lines = q.split("\n").filter((l) => l.trim());
      if (lines.length >= 3 && lines.filter((l) => CHAT_LINE.test(l)).length >= 2) return "conversation";
      return "message";
    };
    const visible = () => [...panel.querySelectorAll(".sb-opt")].filter((o) => !o.closest("[hidden]") && !o.hidden);
    const setActive = (i) => {
      const list = visible();
      list.forEach((o) => o.classList.remove("active"));
      active = list.length ? (i + list.length) % list.length : -1;
      if (active >= 0 && i !== -1) list[active].classList.add("active");
      if (i === -1) active = -1;
    };
    const open = (v) => {
      panel.hidden = !v;
      box.classList.toggle("open", v);
      input.setAttribute("aria-expanded", v);
      if (!v) setActive(-1);
    };
    const grow = () => {
      input.style.height = "44px";
      input.style.height = Math.min(input.scrollHeight, 132) + "px";
    };
    const refresh = () => {
      const q = input.value.trim();
      const g = q ? guess(q) : "";
      kindField.value = "";
      typeChip.hidden = !q;
      typeChip.textContent = q ? "Looks like: " + LABEL[g].toLowerCase() : "";
      clearBtn.hidden = !q;
      box.classList.toggle("has-text", !!q);
      scanGroup.hidden = !q;
      scanOpts.forEach((o) => {
        const k = o.dataset.kind;
        o.classList.toggle("suggested", k === g);
        // a live check only makes sense for something shaped like a link
        o.hidden = k === "website" && g !== "url";
      });
      // tools: filter by what's typed when it is a short word, otherwise show them all
      const word = q.toLowerCase();
      const short = q && word.length <= 20 && !word.includes("\n");
      let shown = 0;
      toolOpts.forEach((o) => {
        const hit = !short || o.dataset.keys.includes(word);
        o.hidden = !hit; if (hit) shown++;
      });
      toolGroup.hidden = !!q && (!short || shown === 0);
      toolLabel.textContent = q ? "Or open a tool" : "Open a tool";
      setActive(-1);
      grow();
    };
    const submitAs = (kind) => { kindField.value = kind || ""; if (input.value.trim()) form.submit(); };

    input.addEventListener("focus", () => { refresh(); open(true); });
    input.addEventListener("input", () => { refresh(); open(true); });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); open(true); setActive(active + 1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); setActive(active < 0 ? -1 : active - 1); }
      else if (e.key === "Escape") { open(false); input.blur(); }
      else if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        const list = visible();
        if (active >= 0 && list[active]) list[active].click();
        else submitAs("");
      }
    });
    panel.addEventListener("mousedown", (e) => e.preventDefault());   // keep focus in the box
    scanOpts.forEach((o) => o.addEventListener("click", () => submitAs(o.dataset.kind)));
    clearBtn.addEventListener("click", () => { input.value = ""; refresh(); input.focus(); });
    document.addEventListener("click", (e) => { if (!box.contains(e.target)) open(false); });
    form.addEventListener("submit", (e) => { if (!input.value.trim()) { e.preventDefault(); input.focus(); } });

    // Ctrl/Cmd+K or "/" focuses the search bar
    document.addEventListener("keydown", (e) => {
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
      if (((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") || (e.key === "/" && !typing)) {
        e.preventDefault(); input.focus(); input.select();
      }
    });
    grow();
  }

  /* ---- password show/hide ---- */
  const pwToggle = document.getElementById("pwToggle");
  if (pwToggle) pwToggle.addEventListener("click", () => {
    const f = document.getElementById("password");
    f.type = f.type === "password" ? "text" : "password";
  });

  /* ---- file dropzone: preview, drag & drop, paste from clipboard ---- */
  const fileInput = document.getElementById("image");
  const dropzone = document.getElementById("dropzone");
  if (fileInput && dropzone) {
    const empty = dropzone.querySelector(".dz-empty");
    const preview = dropzone.querySelector(".dz-preview");
    const img = document.getElementById("dropPreview");
    const nameEl = document.getElementById("dropName");
    const showFile = () => {
      const f = fileInput.files[0];
      if (!f) { preview.hidden = true; empty.hidden = false; return; }
      if (img.src) URL.revokeObjectURL(img.src);
      img.src = URL.createObjectURL(f);
      nameEl.textContent = f.name;
      preview.hidden = false; empty.hidden = true;
    };
    const setFiles = (files) => {
      const imgs = [...files].filter((f) => f.type.startsWith("image/"));
      if (!imgs.length) return;
      const dt = new DataTransfer(); dt.items.add(imgs[0]);
      fileInput.files = dt.files; showFile();
    };
    fileInput.addEventListener("change", showFile);
    [["dragenter", true], ["dragover", true], ["dragleave", false], ["drop", false]].forEach(([ev, on]) =>
      dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.toggle("drag", on); }));
    dropzone.addEventListener("drop", (e) => setFiles(e.dataTransfer.files));
    document.addEventListener("paste", (e) => {
      if (e.clipboardData && e.clipboardData.files.length) setFiles(e.clipboardData.files);
    });
    // "Choose another" should open the picker, not just bubble to the label
    const clear = document.getElementById("dropClear");
    if (clear) clear.addEventListener("click", () => { fileInput.value = ""; showFile(); });
  }

  /* ---- confirm dangerous actions ---- */
  document.querySelectorAll("form[data-confirm]").forEach((f) =>
    f.addEventListener("submit", (e) => { if (!confirm(f.dataset.confirm)) e.preventDefault(); }));

  /* ---- "Analyzing..." state on scan forms ---- */
  document.querySelectorAll("form.scan-form").forEach((f) =>
    f.addEventListener("submit", () => {
      const b = f.querySelector("button[type=submit]");
      if (b) { b.disabled = true; b.textContent = "Analyzing..."; }
    }));
});
