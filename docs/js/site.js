// Figure lightbox: click any figure image to view it full-screen.
(function () {
  const box = document.createElement("div");
  box.className = "lightbox";
  box.innerHTML = '<img alt="">';
  document.body.appendChild(box);
  const img = box.querySelector("img");

  document.querySelectorAll(".fig a").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      img.src = a.getAttribute("href");
      img.alt = a.querySelector("img")?.alt || "";
      box.classList.add("open");
    });
  });
  box.addEventListener("click", () => box.classList.remove("open"));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") box.classList.remove("open"); });
})();

// Table of contents: highlight the section currently in view.
(function () {
  const links = [...document.querySelectorAll(".toc a[href^='#']")];
  if (!links.length) return;
  const targets = links.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
  const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  function update() {
    let current = targets[0];
    for (const t of targets) if (t.getBoundingClientRect().top < 120) current = t;
    links.forEach((a) => a.classList.remove("active"));
    byId.get(current.id)?.classList.add("active");
  }
  document.addEventListener("scroll", update, { passive: true });
  update();
})();
