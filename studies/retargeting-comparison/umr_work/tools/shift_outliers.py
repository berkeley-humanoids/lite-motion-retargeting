import json

s = json.load(open("motions/omomo/shifts.json"))
d = json.load(open("logs/check_body.json"))["sequences"]
out = sorted(((r["shift_m"], k) for k, r in s.items() if abs(r["shift_m"]) > 0.015), reverse=True)
print(len(out))
for sh, k in out:
    f = {key: (v * 1000 if isinstance(v, float) else v) for key, v in d[k]["feet10"].items()}
    print(f"{k:28s} shift {sh * 1000:+6.1f}  first {f['first']:+6.1f} last {f['last']:+6.1f} min {f['min']:+6.1f} "
          f"stance_med {f['stance_median']:+6.1f} p5 {f['stance_p5']:+6.1f} n {f['stance_frames']} frames {d[k]['frames']}")
