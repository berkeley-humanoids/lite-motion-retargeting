"""The HiPHI labels: the support check, the performer group, and no personal facts."""

from lite_motion_retargeting.sources import hiphi


def meta(frame_lu: str, text: str, objects: tuple[str, ...] = (), mirrored: bool = False) -> dict:
  frame, lu = frame_lu.split("-", 1)
  return {
    "frame": frame,
    "lu": lu,
    "frame_lu": frame_lu,
    "text_annotation": text,
    "actor_id": "A999",
    "actor_metadata": {"gender": "male", "height_cm": 180, "weight_kg": 80},
    "mirrored": mirrored,
    "objects": [{"object_category": category} for category in objects],
  }


def test_support_check() -> None:
  assert not hiphi.labels(meta("Posture-sit", "Rest on the chair.", ("chair",))).flags["keyword_ok"]
  assert not hiphi.labels(meta("Change_posture-lean", "While seated on the chair, lean forward.")).flags["keyword_ok"]
  assert not hiphi.labels(meta("Self_motion-step", "Step onto the bench and back down.")).flags["keyword_ok"]
  # The object sits on the floor, not the performer.
  assert hiphi.labels(meta("Adjusting-tweak", "Nudge the box to tweak how squarely it sits.", ("box",))).flags[
    "keyword_ok"
  ]


def test_group_and_properties() -> None:
  labels = hiphi.labels(meta("Bringing-carry", "Carry the box.", ("box",), mirrored=True))
  assert labels.group == "A999"
  assert labels.flags["mirror"]
  assert labels.properties == {"frame": "Bringing", "lu": "carry", "performer": "A999", "object_categories": "box"}
  assert labels.text == [(0.0, "Carry the box.")]
