"""A local footage review with an event timeline; no generated prediction boxes."""

import html
import json
from pathlib import Path

from palletvision_warehouse.artifacts import read_json
from palletvision_warehouse.replay import load_events


def review(run: Path) -> Path:
    plan = read_json(run / "plan.json")
    status = read_json(run / "status.json")
    if status["phase"] != "complete":
        raise ValueError("Review requires a completed replay")
    video = run / "video.mp4"
    source = Path(plan["video"]).resolve()
    if not video.exists():
        video.symlink_to(source)
    events = json.dumps(load_events(run / "events.jsonl")).replace("<", "\\u003c")
    title = html.escape(f"Warehouse event review: {plan['mode']}")
    page = f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{font:16px system-ui;max-width:1200px;margin:30px auto;padding:20px}}
video{{width:70%}} .pair{{display:flex;gap:24px}}
@media(max-width:800px){{.pair{{display:block}}video{{width:100%}}}}
</style>
<h1>{title}</h1>
<p>Clean footage with movement logs. These are crossing records,
not permanent pallet identities.</p>
<div class="pair">
<video controls preload="metadata" src="video.mp4"></video>
<div><h2>Log at playback time</h2><ol id="events"></ol></div>
</div>
<p><a href="events.jsonl">Complete event stream</a> ·
<a href="plan.json">Configuration and input hashes</a> ·
<a href="status.json">Completion record</a></p>
<script>
const events={events};
const video=document.querySelector('video');
video.addEventListener('timeupdate',()=>{{
  const log=document.getElementById('events');
  log.replaceChildren();
  events.filter(e=>e.time_seconds<=video.currentTime).slice(-10).forEach(e=>{{
    const item=document.createElement('li');
    item.textContent=e.time_seconds.toFixed(2)+'s · '+
      e.object_type+' '+e.event_type+' '+e.zone_id;
    log.appendChild(item);
  }});
}});
</script>"""
    path = run / "index.html"
    path.write_text(page)
    return path
