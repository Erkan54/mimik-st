"""Neutral-relative landmark geometry, experimental profiles and timed exercises."""
from __future__ import annotations
import json
import time
from collections import deque
from pathlib import Path
import numpy as np
from basic_v2_common import LABELS

FEATURES = tuple(f"G{i:02}" for i in range(1, 17))
NAMES = ("Kaş içini indirme", "Kaş içini kaldırma", "Kaşları yaklaştırma", "Göz kısma", "Göz açma", "Göz kapama",
         "Ağız köşesini kaldırma", "Ağız köşesini indirme", "Dudak sıkma", "Ağzı yatay germe", "Dudak büzme",
         "Ağız açma", "Burun–üst dudak hareketi", "Üst dudağı kaldırma", "Yanak kaldırma", "Sağ–sol farkı")
MORE = ("Kaşlarının iç kısmını biraz indir.", "Kaşlarının iç kısmını biraz kaldır.", "Kaşlarını biraz yaklaştır.",
        "Gözlerini hafifçe kıs.", "Gözlerini biraz daha aç.", "Göz kapaklarını hafifçe kapat.",
        "Ağız köşelerini biraz kaldır.", "Ağız köşelerini biraz indir.", "Dudaklarını hafifçe sık.",
        "Ağzını biraz yatay ger.", "Dudaklarını hafifçe büz.", "Ağzını biraz daha aç.",
        "Üst dudak çevresindeki hareketi biraz belirginleştir.", "Üst dudağını hafifçe kaldır.",
        "Yanaklarını hafifçe kaldır.", "Ağzının bir tarafını hafifçe belirginleştir.")
LESS = ("Kaş çatmayı biraz gevşet.", "Kaş kaldırmayı biraz azalt.", "Kaşlarını biraz gevşet.",
        "Göz kısılmasını biraz azalt.", "Gözlerini açmayı biraz azalt.", "Göz kapaklarını gevşet.",
        "Gülümsemeyi biraz gevşet.", "Ağız köşelerini biraz gevşet.", "Dudaklarını biraz gevşet.",
        "Ağız gerilmesini biraz azalt.", "Dudak büzmeyi biraz azalt.", "Ağzını biraz kapat.",
        "Burun ve üst dudak çevresini biraz gevşet.", "Üst dudağını biraz gevşet.",
        "Yanaklarını biraz gevşet.", "Sağ ve sol tarafı biraz dengele.")


def load_profiles(root=None):
    root = Path(root or Path(__file__).resolve().parent)
    data = json.loads((root/"rules/studio_profiles_v1.json").read_text(encoding="utf-8"))
    profiles = data["profiles"]
    if len(profiles) < 30 or len({p["id"] for p in profiles}) != len(profiles):
        raise ValueError("At least 30 distinct acting profiles must be retained")
    return profiles


def geometry(landmarks, width, height):
    if len(landmarks) != 478:
        raise ValueError("Expected 478 landmarks")
    p = np.asarray([(x.x*width, x.y*height) for x in landmarks], dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Invalid landmarks")
    axis = p[263]-p[33]
    scale = float(np.linalg.norm(axis))
    if scale < 10:
        raise ValueError("Face scale too small")
    axis /= scale
    rotation = np.asarray([[axis[0], -axis[1]], [axis[1], axis[0]]])
    p = (p-(p[33]+p[263])/2) @ rotation/scale
    d = lambda a, b: float(np.linalg.norm(p[a]-p[b]))
    brow = np.array([(p[55]+p[107])/2, (p[285]+p[336])/2])
    eye_height = (d(159, 145)/max(d(33, 133), .01)+d(386, 374)/max(d(362, 263), .01))/2
    # A lower-lip midpoint moves when the jaw opens and would create a false
    # smile. Use a stable mid-face anchor for corner elevation instead.
    left_curve, right_curve = p[2, 1]-p[61, 1], p[2, 1]-p[291, 1]
    return np.array([np.mean([p[133, 1]-brow[0, 1], p[362, 1]-brow[1, 1]]), np.linalg.norm(brow[1]-brow[0]),
                     eye_height, (left_curve+right_curve)/2, d(61, 291), d(13, 14), d(0, 13)+d(14, 17),
                     d(2, 0), (d(50, 145)+d(280, 374))/2, left_curve-right_curve,
                     (d(98, 50)+d(327, 280))/2], dtype=np.float32)


class RuleEngine:
    def __init__(self, profiles=None):
        self.profiles = profiles or load_profiles()
        self.by_id = {p["id"]: p for p in self.profiles}
        self.baseline = None
        self.smoothed = None
        self.history = deque(maxlen=150)
        self.references = {}
        self.gain = 1.

    def calibrate(self, samples):
        values = np.asarray(samples, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] < 12 or values.shape[1] != 11 or not np.isfinite(values).all():
            raise ValueError("Nötr kayıt için yeterli ve geçerli yüz ölçümü gerekli.")
        if float(np.median(np.std(values, axis=0))) > .04:
            raise ValueError("Yüzün hareket etti. Gevşetip nötr kaydı tekrar dene.")
        self.baseline = np.median(values, axis=0)
        self.references.clear()
        self.reset_tracking()

    def reset_tracking(self):
        self.smoothed = None
        self.history.clear()

    def movements(self, raw):
        if self.baseline is None:
            return None
        b, r = self.baseline, np.asarray(raw)
        v = np.zeros(16, dtype=float)
        v[0], v[1] = (b[0]-r[0])/.045, (r[0]-b[0])/.055
        v[2] = (b[1]-r[1])/.075
        v[3], v[4] = (b[2]-r[2])/.18, (r[2]-b[2])/.18
        v[5] = (b[2]-r[2])/max(b[2], .15)
        v[6], v[7] = (r[3]-b[3])/.09, (b[3]-r[3])/.075
        v[8] = (b[6]-r[6])/.025
        v[9] = (r[4]-b[4])/.18
        v[10] = (b[4]-r[4])/.13
        v[11] = (r[5]-b[5])/.35
        v[12], v[13] = (b[10]-r[10])/.05, (b[7]-r[7])/.07
        v[14] = (b[8]-r[8])/.07
        v[15] = abs(r[9]-b[9])/.07
        return np.clip(v*self.gain, 0, 1)

    def set_reference(self, identifier, values):
        values = np.asarray(values, dtype=float) if values is not None else None
        if identifier not in self.by_id:
            raise ValueError("Bilinmeyen ifade profili.")
        if values is None or values.shape != (16,) or not np.isfinite(values).all() or float(np.linalg.norm(values)) < .2:
            raise ValueError("Referans için daha belirgin bir mimik yap.")
        active = np.flatnonzero(values > .15)
        self.references[identifier] = {FEATURES[i]: [max(0., float(values[i])-.15), min(1., float(values[i])+.15), 1.] for i in active}

    def evaluate(self, raw, now, base_probabilities=None, intensity=1.):
        values = self.movements(raw)
        if values is None:
            return None
        self.smoothed = values if self.smoothed is None else .35*values+.65*self.smoothed
        values = self.smoothed.copy()
        self.history.append((float(now), values))
        while self.history and now-self.history[0][0] > 3.:
            self.history.popleft()
        evaluations = {}
        for profile in self.profiles:
            targets = self.references.get(profile["id"], profile["targets"])
            detail, total, weighted = [], 0., 0.
            required, activation = 0., 0.
            for key, (low, high, weight) in targets.items():
                i = FEATURES.index(key)
                if low >= .15 and profile["id"] not in self.references:
                    low, high = min(.95, low*intensity), min(1., high*intensity)
                value = float(values[i])
                distance = max(low-value, value-high, 0.)
                membership = float(np.clip(1-distance/.35, 0, 1))
                weighted += membership*weight
                total += weight
                if low > 0:
                    required += weight
                    activation += min(1., value/low)*weight
                detail.append({"feature": key, "name": NAMES[i], "value": value, "low": low, "high": high,
                               "match": membership, "weight": weight, "error": distance*weight,
                               "advice": MORE[i] if value < low else LESS[i]})
            coverage = activation/required if required else 1.
            match = weighted/max(total, 1e-9)*coverage*100
            # Sparse recipes must not win a compound expression merely by
            # ignoring a strongly active upper-face region.
            modeled = set(targets) | set(profile["geometry"])
            unexplained, unexplained_index = 0., None
            for region in ((0, 1, 2), (3, 4, 5)):
                if not any(FEATURES[i] in modeled for i in region):
                    i = max(region, key=lambda j: values[j])
                    if values[i] > unexplained:
                        unexplained, unexplained_index = float(values[i]), i
            match = max(0., match-14*unexplained)
            temporal = self.temporal(profile["temporal"], now)
            repeating = "repeated_opening" in profile["temporal"]
            # A still open mouth must not pass an exercise that requires
            # repeated openings, including before enough history is collected.
            final = match*(.65+.35*(temporal or 0.)/100) if repeating else match if temporal is None else match*(.88+.12*temporal/100)
            prior = None
            if base_probabilities is not None:
                prior = min(1., sum(float(base_probabilities[LABELS[p]]) for p in profile["parents"]))
            rank = final if prior is None else .9*final+10*prior
            worst = max(detail, key=lambda d: d["error"])
            advice = "İfadeyi koru; hareketlerin hedef aralığında." if worst["error"] < .08 else worst["advice"]
            if worst["error"] < .08 and unexplained > .25:
                advice = LESS[unexplained_index]
            if repeating and (temporal is None or temporal < 70) and match >= 65:
                advice = "Ağzını hafifçe açıp kapatarak hareketin ritmini sürdür."
            evaluations[profile["id"]] = {"score": float(final), "geometry_score": float(match), "temporal_score": temporal,
                                         "ranking_score": float(rank), "detail": detail, "advice": advice,
                                         "reference_used": profile["id"] in self.references}
        ranked = sorted(self.profiles, key=lambda p: -evaluations[p["id"]]["ranking_score"])
        top = ranked[0]
        title = top["title_tr"]
        if top["id"] in ("E037", "E038"):
            title = "Acı / buruk tebessüm adayı"
        elif evaluations[top["id"]]["ranking_score"]-evaluations[ranked[1]["id"]]["ranking_score"] < 3 and top["id"] != "E001":
            title += " · yakın aday"
        return {"values": values, "profiles": evaluations, "ranked": [p["id"] for p in ranked], "title": title}

    def temporal(self, kind, now):
        if len(self.history) < 8 or now-self.history[0][0] < .65:
            return None
        recent = np.asarray([v for t, v in self.history if now-t < 1.3])
        variation = float(np.std(recent, axis=0).mean())
        change = float(np.abs(recent[-1]-recent[0]).mean())
        if "repeated_opening" in kind:
            openings = np.asarray([v[11] for t, v in self.history if now-t < 2.5])
            differences = np.diff(openings)
            signs = np.sign(differences[np.abs(differences) >= .008])
            reversals = int(np.count_nonzero(signs[1:] != signs[:-1]))
            return float(np.clip(np.std(openings)/.16, 0, 1)*min(1., reversals/2)*100)
        if kind in ("stable", "hold", "slow_hold", "sustained", "sustained_tension", "asymmetric_hold", "compound_hold", "onset_then_freeze"):
            return float(np.clip(1-variation/.15, 0, 1)*100)
        if "repeat" in kind or "alternating" in kind:
            return float(np.clip(variation/.13, 0, 1)*100)
        if "suppression" in kind or "release" in kind:
            return float(np.clip(change/.18, 0, 1)*100)
        return float(np.clip(.6+change/.3, 0, 1)*100)


class ExerciseSession:
    def __init__(self):
        self.active = False
        self.profile = None
        self.elapsed = 0.
        self.last = None
        self.scores = []
        self.hold_seconds = 0.
        self.completed = None

    def start(self, profile, now):
        self.active, self.profile, self.elapsed, self.last = True, profile, 0., float(now)
        self.scores, self.hold_seconds, self.completed = [], 0., None

    def update(self, now, valid, score=None):
        if not self.active:
            return None
        delta = max(0., min(float(now)-self.last, .3))
        self.last = float(now)
        if valid:
            self.elapsed += delta
        phases = self.profile["phases"]
        cursor = 0.
        current = len(phases)-1
        for i, (_, seconds) in enumerate(phases):
            if self.elapsed < cursor+seconds:
                current = i
                break
            cursor += seconds
        if valid and score is not None and current in (1, 2):
            self.scores.append(float(score))
        if valid and score is not None and current == 2 and score >= 70:
            self.hold_seconds += delta
        total = sum(x[1] for x in phases)
        if self.elapsed >= total:
            self.active = False
            self.completed = {"profile_id": self.profile["id"], "profile_title": self.profile["title_tr"],
                              "average_match": float(np.mean(self.scores)) if self.scores else None,
                              "best_match": max(self.scores) if self.scores else None,
                              "hold_seconds": min(self.hold_seconds, phases[2][1]), "valid_measurements": len(self.scores)}
        return {"phase": phases[current][0], "phase_index": current, "progress": min(1., self.elapsed/total),
                "remaining": max(0., total-self.elapsed), "paused": not valid, "completed": self.completed}
