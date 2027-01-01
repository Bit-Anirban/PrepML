import streamlit as st

# Translucent accents + inherited text colours, so everything reads well in light and dark mode
CSS = """
<style>
:root {
  --pm-accent: #7C5CFF;
  --pm-accent-2: #22C3A6;
  --pm-accent-soft: rgba(124, 92, 255, 0.12);
  --pm-border: rgba(128, 128, 160, 0.25);
  --pm-muted: rgba(128, 128, 150, 0.95);
}
.block-container { padding-top: 2.2rem; max-width: 1250px; }

/* ---------- brand ---------- */
.pm-brand { display: flex; align-items: center; gap: .6rem; margin-bottom: .2rem; }
.pm-logo { width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-size: 1.25rem;
           background: linear-gradient(135deg, var(--pm-accent), var(--pm-accent-2)); color: white; }
.pm-brand-name { font-weight: 800; font-size: 1.35rem; letter-spacing: -.02em; }
.pm-brand-tag { color: var(--pm-muted); font-size: .82rem; margin-bottom: .4rem; }
.pm-section { font-size: .72rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;
              color: var(--pm-muted); margin: 1.1rem 0 .35rem; }

/* ---------- hero ---------- */
.pm-hero { padding: 2.6rem 2.4rem 2.2rem; border-radius: 22px; border: 1px solid var(--pm-border);
           background:
             radial-gradient(900px 300px at 0% 0%, rgba(124,92,255,.20), transparent 60%),
             radial-gradient(700px 300px at 100% 100%, rgba(34,195,166,.16), transparent 60%);
           margin-bottom: 1.4rem; }
.pm-pill { display: inline-block; padding: .28rem .75rem; border-radius: 999px; font-size: .78rem; font-weight: 600;
           background: var(--pm-accent-soft); color: var(--pm-accent); border: 1px solid rgba(124,92,255,.35); }
.pm-hero h1 { font-size: clamp(2rem, 4.2vw, 3.3rem); line-height: 1.08; font-weight: 800; letter-spacing: -.035em;
              margin: .9rem 0 .7rem; padding: 0; text-wrap: balance; }
.pm-grad { background: linear-gradient(90deg, var(--pm-accent), var(--pm-accent-2));
           -webkit-background-clip: text; background-clip: text; color: transparent; }
.pm-hero p { font-size: 1.08rem; max-width: 760px; color: var(--pm-muted); margin: 0; }
.pm-stats { display: flex; flex-wrap: wrap; gap: 1.6rem; margin-top: 1.4rem; }
.pm-stat b { display: block; font-size: 1.35rem; }
.pm-stat span { color: var(--pm-muted); font-size: .82rem; }

/* ---------- cards ---------- */
.pm-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: .9rem; margin: .4rem 0 1.4rem; }
@media (max-width: 1100px) { .pm-grid { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 640px)  { .pm-grid { grid-template-columns: 1fr; } }
.pm-card { border: 1px solid var(--pm-border); border-radius: 16px; padding: 1.1rem 1.15rem; background: rgba(128,128,160,.05); }
.pm-card .pm-ico { width: 36px; height: 36px; border-radius: 10px; display: grid; place-items: center;
                   background: var(--pm-accent-soft); font-size: 1.1rem; margin-bottom: .6rem; }
.pm-card h4 { margin: 0 0 .3rem; padding: 0; font-size: 1rem; }
.pm-card p { margin: 0; color: var(--pm-muted); font-size: .88rem; line-height: 1.45; }

.pm-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: .9rem; margin: .4rem 0 1.4rem; }
.pm-step { display: flex; gap: .7rem; align-items: flex-start; }
.pm-num { flex: none; width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; font-weight: 700;
          font-size: .85rem; color: white; background: linear-gradient(135deg, var(--pm-accent), var(--pm-accent-2)); }
.pm-step b { display: block; font-size: .95rem; }
.pm-step span { color: var(--pm-muted); font-size: .85rem; }

.pm-h2 { font-size: 1.25rem; font-weight: 750; margin: .6rem 0 .2rem; letter-spacing: -.01em; }

/* ---------- dataset header ---------- */
.pm-dataset { display: flex; flex-wrap: wrap; align-items: center; gap: .55rem; padding: .85rem 1.1rem;
              border: 1px solid var(--pm-border); border-radius: 14px; margin-bottom: .9rem;
              background: linear-gradient(90deg, rgba(124,92,255,.08), rgba(34,195,166,.05)); }
.pm-dataset .pm-file { font-weight: 700; font-size: 1.05rem; margin-right: .4rem; }
.pm-chip { padding: .2rem .65rem; border-radius: 999px; font-size: .8rem; border: 1px solid var(--pm-border); }

/* ---------- AI status ---------- */
.pm-status { display: flex; align-items: center; gap: .5rem; font-size: .85rem; font-weight: 600; margin: .1rem 0 .5rem; }
.pm-dot { width: 9px; height: 9px; border-radius: 50%; }
.pm-dot.on { background: #22C3A6; box-shadow: 0 0 0 3px rgba(34,195,166,.25); }
.pm-dot.ready { background: #F5B942; box-shadow: 0 0 0 3px rgba(245,185,66,.25); }
.pm-dot.off { background: rgba(128,128,150,.7); }

/* tabs: a bit more breathing room */
.stTabs [data-baseweb="tab-list"] { gap: .25rem; }
.stTabs [data-baseweb="tab"] { padding: .55rem .9rem; }
</style>
"""


def inject():
    st.html(CSS)


def section(label: str):
    """Small uppercase section label (used in the sidebar)."""
    st.html(f'<div class="pm-section">{label}</div>')
