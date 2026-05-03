/* Render a lesson-metadata panel as a sibling of Material's built-in
   secondary TOC, then hide Material's TOC via CSS. We do NOT mutate
   Material's own DOM — its scroll-spy keeps operating on its hidden
   list and never interferes with our panel.
*/
(function () {
  function buildPanel(lessons) {
    var panel = document.createElement("div");
    panel.className = "lesson-toc";

    var title = document.createElement("div");
    title.className = "lesson-toc__title";
    title.textContent = "On this page";
    panel.appendChild(title);

    lessons.forEach(function (lesson) {
      var card = document.createElement("a");
      card.className = "lesson-toc__card";
      card.href = "#" + lesson.el.id;
      card.dataset.lessonNum = String(lesson.num);

      var num = document.createElement("div");
      num.className = "lesson-toc__num";
      num.textContent = "Lesson " + lesson.num;
      card.appendChild(num);

      var topic = document.createElement("div");
      topic.className = "lesson-toc__topic";
      topic.textContent = lesson.meta.topic || "";
      card.appendChild(topic);

      var meta = lesson.meta;
      var badges = document.createElement("div");
      badges.className = "lesson-toc__badges";
      if (meta.level) {
        var b = document.createElement("span");
        b.className = "lesson-toc__badge lesson-toc__badge--level level-" + meta.level.toLowerCase();
        b.textContent = meta.level;
        badges.appendChild(b);
      }
      if (meta.week) {
        var w = document.createElement("span");
        w.className = "lesson-toc__badge lesson-toc__badge--week";
        w.textContent = "Week " + meta.week;
        badges.appendChild(w);
      }
      (meta.mathDesc || meta.math || []).forEach(function (m) {
        var label = String(m);
        var short = label.split(":")[0].trim();
        var span = document.createElement("span");
        span.className = "lesson-toc__badge lesson-toc__badge--math";
        span.title = label;
        span.textContent = short;
        badges.appendChild(span);
      });
      if (badges.children.length) card.appendChild(badges);

      var concepts = (meta.concepts || []).slice(0, 8);
      if (concepts.length) {
        var list = document.createElement("div");
        list.className = "lesson-toc__concepts";
        concepts.forEach(function (c) {
          var chip = document.createElement("span");
          chip.className = "lesson-toc__concept";
          chip.textContent = c;
          list.appendChild(chip);
        });
        card.appendChild(list);
      }

      panel.appendChild(card);
    });

    return panel;
  }

  function init() {
    if (!window.lessonMeta) return;

    var sidebar = document.querySelector(".md-sidebar--secondary");
    if (!sidebar) return;
    var inner = sidebar.querySelector(".md-sidebar__inner");
    if (!inner) return;

    // Find lessons referenced by headings on the current page.
    var lessons = [];
    document.querySelectorAll(".md-content h2[id], .md-content h3[id], .md-content h4[id]").forEach(function (h) {
      var match = h.textContent.match(/Lesson\s+(\d+)/i);
      if (!match) return;
      var num = parseInt(match[1], 10);
      var meta = window.lessonMeta[String(num)];
      if (!meta) return;
      lessons.push({ el: h, num: num, meta: meta });
    });

    // Remove any previous injection (handles instant-nav re-runs).
    var prev = inner.querySelector(":scope > .lesson-toc");
    if (prev) prev.remove();
    sidebar.classList.remove("lesson-toc-active");

    if (lessons.length === 0) return;

    var panel = buildPanel(lessons);
    // Insert as a SIBLING of <nav class="md-nav md-nav--secondary"> inside
    // .md-sidebar__inner — entirely outside Material's nav structure, so
    // Material's sticky title and scroll-spy never interact with it.
    inner.insertBefore(panel, inner.firstChild);
    sidebar.classList.add("lesson-toc-active");

    // Scroll-spy.
    var cards = panel.querySelectorAll(".lesson-toc__card");
    function onScroll() {
      var scrollY = window.scrollY + 140;
      var current = null;
      for (var i = 0; i < lessons.length; i++) {
        if (lessons[i].el.offsetTop <= scrollY) {
          current = lessons[i].num;
        } else {
          break;
        }
      }
      cards.forEach(function (c) {
        if (parseInt(c.dataset.lessonNum, 10) === current) {
          c.classList.add("is-active");
        } else {
          c.classList.remove("is-active");
        }
      });
    }
    if (window.__lessonTocScroll) {
      window.removeEventListener("scroll", window.__lessonTocScroll);
    }
    window.__lessonTocScroll = onScroll;
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
