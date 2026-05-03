(function () {
  var mq = window.matchMedia('(prefers-color-scheme: dark)');

  function apply(isDark) {
    var body = document.body;
    if (!body) return;
    body.setAttribute('data-md-color-scheme', isDark ? 'slate' : 'default');
    body.setAttribute('data-md-color-primary', isDark ? 'black' : 'white');
  }

  function init() { apply(mq.matches); }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

  // Re-apply when the OS preference flips.
  if (mq.addEventListener) {
    mq.addEventListener('change', function (e) { apply(e.matches); });
  } else if (mq.addListener) {
    mq.addListener(function (e) { apply(e.matches); });
  }

  // Material's instant-navigation swaps body content on link clicks; the
  // body attribute survives, but re-apply defensively in case Material's
  // own palette initialiser runs again after navigation.
  if (typeof window.document$ !== 'undefined' && window.document$.subscribe) {
    window.document$.subscribe(function () { apply(mq.matches); });
  }
})();
