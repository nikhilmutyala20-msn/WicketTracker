(() => {
  const emblem = document.getElementById("heroEmblem");
  if (!emblem) return;
  const setActive = (active) => emblem.classList.toggle("is-active", active);
  emblem.addEventListener("pointerenter", () => setActive(true));
  emblem.addEventListener("pointerleave", () => { setActive(false); emblem.style.setProperty("--tilt-x", "0deg"); emblem.style.setProperty("--tilt-y", "0deg"); });
  emblem.addEventListener("focus", () => setActive(true));
  emblem.addEventListener("blur", () => setActive(false));
  emblem.addEventListener("pointermove", (event) => {
    if (event.pointerType === "touch") return;
    const rect = emblem.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width - 0.5;
    const y = (event.clientY - rect.top) / rect.height - 0.5;
    emblem.style.setProperty("--tilt-x", `${-y * 9}deg`);
    emblem.style.setProperty("--tilt-y", `${x * 11}deg`);
  });
})();
