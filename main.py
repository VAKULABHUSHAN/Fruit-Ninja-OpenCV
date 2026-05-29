import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("ABSL_LOGGING_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import random
import time
import math
import sys
import types
from collections import deque


def _skip_mediapipe_tensorflow_doc_import():
    """
    MediaPipe imports TensorFlow doc helpers when TensorFlow is installed.
    This game does not use TensorFlow, and older MediaPipe pins protobuf in a
    way that can make that optional docs import fail before the game starts.
    """
    if "tensorflow.tools.docs.doc_controls" in sys.modules:
        return

    tensorflow_mod = types.ModuleType("tensorflow")
    tools_mod = types.ModuleType("tensorflow.tools")
    docs_mod = types.ModuleType("tensorflow.tools.docs")
    doc_controls_mod = types.ModuleType("tensorflow.tools.docs.doc_controls")

    def do_not_generate_docs(obj=None):
        return obj if obj is not None else (lambda wrapped: wrapped)

    doc_controls_mod.do_not_generate_docs = do_not_generate_docs
    docs_mod.doc_controls = doc_controls_mod
    tools_mod.docs = docs_mod
    tensorflow_mod.tools = tools_mod

    sys.modules.setdefault("tensorflow", tensorflow_mod)
    sys.modules.setdefault("tensorflow.tools", tools_mod)
    sys.modules.setdefault("tensorflow.tools.docs", docs_mod)
    sys.modules.setdefault("tensorflow.tools.docs.doc_controls", doc_controls_mod)


_skip_mediapipe_tensorflow_doc_import()

import mediapipe as mp

# Validate MediaPipe has the legacy solutions API (requires <= 0.10.14)
if not hasattr(mp, 'solutions'):
    raise ImportError(
        "This game requires mediapipe with the solutions API.\n"
        "Please install the correct version:\n"
        "  pip install mediapipe==0.10.14"
    )


# =============================================================================
# PARTICLE SYSTEM
# =============================================================================
class Particle:
    """Single particle for explosion/juice splash effects on slice."""

    def __init__(self, x, y, color):
        self.x = float(x)
        self.y = float(y)
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(3, 12)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed - random.uniform(0, 4)  # bias upward
        self.life = 1.0
        self.decay = random.uniform(0.018, 0.055)
        self.size = random.randint(3, 9)
        self.color = tuple(int(c) for c in color)
        self.gravity = 0.35

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += self.gravity
        self.vx *= 0.97
        self.life -= self.decay

    def draw(self, frame):
        if self.life <= 0:
            return
        alpha = max(0.0, self.life)
        size = max(1, int(self.size * alpha))
        cx, cy = int(self.x), int(self.y)
        h, w = frame.shape[:2]
        if 0 <= cx < w and 0 <= cy < h:
            color = tuple(min(255, int(c * alpha)) for c in self.color)
            cv2.circle(frame, (cx, cy), size, color, -1)

    @property
    def alive(self):
        return self.life > 0


# =============================================================================
# SCORE POPUP
# =============================================================================
class ScorePopup:
    """Floating score text that rises and fades away after a slice."""

    def __init__(self, x, y, text, color=(255, 255, 0)):
        self.x = float(x)
        self.y = float(y)
        self.text = text
        self.color = tuple(int(c) for c in color)
        self.life = 1.0
        self.vy = -2.5

    def update(self):
        self.y += self.vy
        self.vy *= 0.97  # decelerate
        self.life -= 0.022

    def draw(self, frame):
        if self.life <= 0:
            return
        alpha = max(0.0, self.life)
        color = tuple(min(255, int(c * alpha)) for c in self.color)
        # Shadow for readability
        cv2.putText(frame, self.text, (int(self.x) + 2, int(self.y) + 2),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, self.text, (int(self.x), int(self.y)),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2, cv2.LINE_AA)

    @property
    def alive(self):
        return self.life > 0


# =============================================================================
# FRUIT CLASS
# =============================================================================
class Fruit:
    """
    A fruit or bomb that spawns at the bottom edge and flies upward.
    Physics: projectile motion with constant downward gravity each frame.
    Slicing is detected via distance from fingertip to fruit center.
    """

    # All fruit types with BGR colors (OpenCV uses BGR, not RGB)
    FRUIT_TYPES = [
        {"name": "watermelon", "color": (50,  200,  50), "inner": (60,  80,  200), "radius": 40, "points": 10},
        {"name": "orange",     "color": (30,  140, 255), "inner": (10,  90,  215), "radius": 33, "points": 15},
        {"name": "apple",      "color": (40,   40, 220), "inner": (60,  60,  255), "radius": 30, "points": 15},
        {"name": "grape",      "color": (180,  60, 180), "inner": (210, 100, 210), "radius": 26, "points": 20},
        {"name": "lemon",      "color": (0,   220, 240), "inner": (0,   200, 255), "radius": 28, "points": 20},
        {"name": "strawberry", "color": (60,   60, 230), "inner": (100, 100, 255), "radius": 27, "points": 25},
        {"name": "kiwi",       "color": (30,  120,  30), "inner": (200, 230, 150), "radius": 29, "points": 20},
    ]

    def __init__(self, screen_w, screen_h, difficulty=1.0, is_bomb=False):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.is_bomb = is_bomb
        self.sliced = False
        self.missed = False
        self.age = 0

        # Spawn at bottom with random horizontal position (avoid screen edges)
        margin = 80
        self.x = float(random.randint(margin, screen_w - margin))
        self.y = float(screen_h + 45)

        # Randomized upward velocity; scales gently with difficulty
        base_speed = random.uniform(14, 21)
        speed_mult = 1.0 + (difficulty - 1.0) * 0.12
        self.vy = -(base_speed * speed_mult)
        self.vx = random.uniform(-3.5, 3.5)
        self.gravity = 0.42  # px/frame² downward acceleration

        # Visual rotation
        self.angle = float(random.randint(0, 360))
        self.angular_velocity = random.uniform(-6, 6)

        if is_bomb:
            self.radius = 32
            self.color = (25, 25, 25)
            self.inner_color = (0, 0, 160)
            self.points = 0
            self.name = "bomb"
        else:
            ftype = random.choice(self.FRUIT_TYPES)
            self.radius = ftype["radius"]
            self.color = ftype["color"]
            self.inner_color = ftype["inner"]
            self.points = ftype["points"]
            self.name = ftype["name"]

    def update(self):
        """Apply one frame of physics."""
        self.vy += self.gravity
        self.x += self.vx
        self.y += self.vy
        self.angle = (self.angle + self.angular_velocity) % 360
        self.age += 1

        # Missed = fell off bottom after reaching peak
        if self.y > self.screen_h + 70 and self.vy > 0:
            self.missed = True

    def draw(self, frame):
        """Render using only OpenCV drawing primitives."""
        if self.sliced:
            return
        cx, cy = int(self.x), int(self.y)
        r = self.radius

        if self.is_bomb:
            # --- BOMB ---
            # Drop shadow
            cv2.circle(frame, (cx + 4, cy + 5), r, (0, 0, 0), -1)
            # Main body (dark sphere)
            cv2.circle(frame, (cx, cy), r, (25, 25, 25), -1)
            # Rim highlight
            cv2.circle(frame, (cx, cy), r, (80, 80, 80), 2)
            # Danger cross
            cv2.line(frame, (cx - r//2, cy - r//2), (cx + r//2, cy + r//2), (160, 30, 30), 3)
            cv2.line(frame, (cx + r//2, cy - r//2), (cx - r//2, cy + r//2), (160, 30, 30), 3)
            # Fuse wire
            fuse_top = (cx + 4, cy - r - 18)
            cv2.line(frame, (cx + 3, cy - r), fuse_top, (60, 180, 220), 2)
            # Animated spark at fuse tip
            if (self.age // 5) % 2 == 0:
                cv2.circle(frame, fuse_top, 5, (0, 180, 255), -1)
                cv2.circle(frame, fuse_top, 8, (0, 120, 200), 1)
            # Danger red glow ring
            pulse = int(40 * abs(math.sin(self.age * 0.14)))
            cv2.circle(frame, (cx, cy), r + 6 + pulse // 10, (0, 0, 80 + pulse), 2)

        else:
            # --- FRUIT ---
            # Drop shadow
            cv2.circle(frame, (cx + 4, cy + 5), r, (0, 0, 0), -1)
            # Main fruit body
            cv2.circle(frame, (cx, cy), r, self.color, -1)
            # Inner highlight / flesh color
            hi_x = cx - r // 3
            hi_y = cy - r // 3
            cv2.circle(frame, (hi_x, hi_y), r // 3, self.inner_color, -1)
            # Specular white dot
            cv2.circle(frame, (hi_x - 3, hi_y - 3), max(2, r // 7), (240, 240, 240), -1)
            # Dark outline
            outline = tuple(max(0, c - 50) for c in self.color)
            cv2.circle(frame, (cx, cy), r, outline, 2)

            # --- Per-fruit detail marks ---
            if self.name == "watermelon":
                # Green stripes
                for i in range(-2, 3):
                    stripe_x = cx + i * 11
                    y1 = int(cy - math.sqrt(max(0, r**2 - (stripe_x - cx)**2)))
                    y2 = int(cy + math.sqrt(max(0, r**2 - (stripe_x - cx)**2)))
                    if y2 > y1:
                        cv2.line(frame, (stripe_x, y1), (stripe_x, y2), (30, 130, 30), 1)
            elif self.name == "kiwi":
                # Seed pattern
                for angle_deg in range(0, 360, 45):
                    rad = math.radians(angle_deg)
                    sx = int(cx + (r * 0.5) * math.cos(rad))
                    sy = int(cy + (r * 0.5) * math.sin(rad))
                    cv2.ellipse(frame, (sx, sy), (2, 4), angle_deg, 0, 360, (30, 60, 10), -1)
            elif self.name == "grape":
                # Cluster: draw extra circles
                cv2.circle(frame, (cx - r//3, cy - r//4), r//2, self.color, -1)
                cv2.circle(frame, (cx + r//3, cy - r//4), r//2, self.color, -1)
            elif self.name == "strawberry":
                # Seed dots
                seed_positions = [(-6, -4), (6, -4), (0, 4), (-8, 4), (8, 4)]
                for sx, sy in seed_positions:
                    cv2.circle(frame, (cx + sx, cy + sy), 2, (255, 220, 200), -1)
                # Leaf top
                cv2.line(frame, (cx - 6, cy - r), (cx, cy - r - 8), (30, 150, 30), 2)
                cv2.line(frame, (cx + 6, cy - r), (cx, cy - r - 8), (30, 150, 30), 2)

    def check_collision(self, fx, fy):
        """True if fingertip (fx, fy) is within slice radius of fruit center."""
        dist = math.sqrt((fx - self.x)**2 + (fy - self.y)**2)
        return dist < (self.radius + 14)

    def spawn_particles(self):
        """Create a burst of particles for the slice/explosion effect."""
        particles = []
        count = 25 if not self.is_bomb else 40

        for _ in range(count):
            if self.is_bomb:
                color = random.choice([
                    (0, 0, 255), (0, 100, 255), (50, 50, 50), (200, 180, 80)
                ])
            else:
                # Vary fruit color slightly for dynamic look
                b = min(255, self.color[0] + random.randint(-40, 80))
                g = min(255, self.color[1] + random.randint(-40, 80))
                r = min(255, self.color[2] + random.randint(-40, 80))
                color = (b, g, r)
            particles.append(Particle(self.x, self.y, color))

        # Large slow "juice" splatter particles
        for _ in range(10):
            p = Particle(self.x, self.y, self.color)
            p.size = random.randint(9, 20)
            p.decay = 0.012
            p.vx *= 0.6
            p.vy *= 0.6
            particles.append(p)

        return particles


# =============================================================================
# SLASH TRAIL
# =============================================================================
class SlashTrail:
    """
    Stores recent fingertip positions with timestamps.
    Renders a layered neon glow trail that fades over ~0.25 seconds.
    Velocity is used to gate slicing (must be a real swipe, not hover).
    """

    def __init__(self, max_length=22):
        self.points = deque(maxlen=max_length)  # (x, y, timestamp)

    def add(self, x, y):
        self.points.append((int(x), int(y), time.time()))

    def draw(self, frame):
        pts = list(self.points)
        if len(pts) < 2:
            return
        now = time.time()

        for i in range(1, len(pts)):
            x1, y1, t1 = pts[i - 1]
            x2, y2, t2 = pts[i]

            age = now - t2
            alpha = max(0.0, 1.0 - age * 6.0)  # fade in ~0.17s
            if alpha <= 0:
                continue

            ratio = i / len(pts)
            thickness = max(1, int(11 * ratio * alpha))

            # Outer glow layer (cyan)
            glow = (int(255 * alpha * 0.4), int(200 * alpha), int(255 * alpha))
            cv2.line(frame, (x1, y1), (x2, y2), glow, thickness + 8, cv2.LINE_AA)

            # Mid layer (bright white-cyan)
            mid = (int(180 * alpha), int(240 * alpha), int(255 * alpha))
            cv2.line(frame, (x1, y1), (x2, y2), mid, thickness + 3, cv2.LINE_AA)

            # Core (pure white)
            core = (int(255 * alpha), int(255 * alpha), int(255 * alpha))
            cv2.line(frame, (x1, y1), (x2, y2), core, max(1, thickness - 2), cv2.LINE_AA)

    def clear(self):
        self.points.clear()

    @property
    def velocity(self):
        """Approximate pixel-per-frame speed of the last few trail points."""
        pts = list(self.points)
        if len(pts) < 4:
            return 0.0
        x1, y1, _ = pts[-4]
        x2, y2, _ = pts[-1]
        return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


# =============================================================================
# GAME STATE
# =============================================================================
class GameState:
    """
    Central game state. Manages:
      - Score, lives, combo system
      - Fruit/bomb spawning (difficulty ramps with time)
      - Particle, popup collections
      - Game flow: playing / paused / game_over
    """

    COMBO_WINDOW = 1.3       # seconds before combo resets
    MIN_SLICE_VELOCITY = 8   # px threshold to register a slice

    def __init__(self, screen_w, screen_h):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.reset()

    def reset(self):
        """Full game reset."""
        self.score = 0
        self.lives = 3
        self.combo = 0
        self.max_combo = 0
        self.fruits = []
        self.particles = []
        self.popups = []
        self.slash_trail = SlashTrail()
        self.game_over = False
        self.bomb_hit = False
        self.paused = False
        self.start_time = time.time()
        self.last_spawn_time = time.time()
        self.last_slice_time = 0.0
        self.total_sliced = 0
        self.total_missed = 0
        self._frame = 0

    # ------------------------------------------------------------------
    # Difficulty / spawning
    # ------------------------------------------------------------------

    @property
    def difficulty(self):
        """Smoothly ramps from 1.0 → ~3.5 over 2 minutes."""
        elapsed = time.time() - self.start_time
        return 1.0 + elapsed / 40.0

    @property
    def spawn_interval(self):
        """Time between fruit spawns decreases as difficulty grows."""
        return max(0.5, 1.9 / self.difficulty)

    def _maybe_spawn(self):
        now = time.time()
        if now - self.last_spawn_time < self.spawn_interval:
            return
        self.last_spawn_time = now
        diff = self.difficulty

        # Bomb probability: 6% → max 22% at high difficulty
        bomb_chance = min(0.22, 0.06 + (diff - 1.0) * 0.055)
        is_bomb = random.random() < bomb_chance
        self.fruits.append(Fruit(self.screen_w, self.screen_h, diff, is_bomb))

        # At higher difficulty occasionally spawn a second fruit
        if diff > 1.7 and random.random() < 0.38:
            bonus = Fruit(self.screen_w, self.screen_h, diff)
            bonus.y += random.randint(20, 70)  # stagger vertically
            self.fruits.append(bonus)

    # ------------------------------------------------------------------
    # Physics update
    # ------------------------------------------------------------------

    def _update_fruits(self):
        """Move all fruits; retire missed ones and subtract a life."""
        for fruit in self.fruits:
            if not fruit.sliced:
                fruit.update()

        surviving = []
        for fruit in self.fruits:
            if fruit.missed and not fruit.sliced:
                if not fruit.is_bomb:
                    self.lives -= 1
                    self.combo = 0  # miss breaks combo
                    self.total_missed += 1
            else:
                surviving.append(fruit)
        self.fruits = surviving

    # ------------------------------------------------------------------
    # Collision / slicing
    # ------------------------------------------------------------------

    def _check_slices(self, finger_x, finger_y, trail_velocity):
        """Detect finger–fruit collision and score accordingly."""
        if finger_x is None or finger_y is None:
            return
        if trail_velocity < self.MIN_SLICE_VELOCITY:
            return  # must be a real swipe, not a hover

        now = time.time()

        for fruit in self.fruits:
            if fruit.sliced or fruit.missed:
                continue
            if not fruit.check_collision(finger_x, finger_y):
                continue

            # --- HIT ---
            fruit.sliced = True
            self.particles.extend(fruit.spawn_particles())

            if fruit.is_bomb:
                self.bomb_hit = True
                self.game_over = True
                self.lives = 0
                self.combo = 0
                self.popups.append(ScorePopup(
                    int(fruit.x) - 45, int(fruit.y),
                    "BOOM!", (0, 0, 255)
                ))
                return  # stop immediately

            # Update combo window
            if now - self.last_slice_time < self.COMBO_WINDOW:
                self.combo += 1
            else:
                self.combo = 1
            self.last_slice_time = now
            self.max_combo = max(self.max_combo, self.combo)
            self.total_sliced += 1

            # Score = base × combo multiplier
            multiplier = 1.0 + (self.combo - 1) * 0.5
            earned = int(fruit.points * multiplier)
            self.score += earned

            # Score popup
            popup_color = (0, 255, 150) if self.combo < 3 else (0, 200, 255) if self.combo < 6 else (50, 50, 255)
            popup_text = f"+{earned}" if self.combo < 3 else f"+{earned}  x{self.combo}!"
            self.popups.append(ScorePopup(int(fruit.x) - 25, int(fruit.y) - 20, popup_text, popup_color))

            if self.combo >= 3:
                self.popups.append(ScorePopup(
                    int(fruit.x) - 50, int(fruit.y) - 60,
                    f"COMBO x{self.combo}!", (30, 160, 255)
                ))

        if self.lives <= 0:
            self.game_over = True

    # ------------------------------------------------------------------
    # Master update
    # ------------------------------------------------------------------

    def update(self, finger_x, finger_y, trail_velocity):
        """Called once per frame with current finger position."""
        # Always update visuals even when paused/over
        for p in self.particles:
            p.update()
        self.particles = [p for p in self.particles if p.alive]

        for popup in self.popups:
            popup.update()
        self.popups = [p for p in self.popups if p.alive]

        if self.game_over or self.paused:
            return

        self._maybe_spawn()
        self._update_fruits()
        self._check_slices(finger_x, finger_y, trail_velocity)
        self._frame += 1


# =============================================================================
# HUD
# =============================================================================
class HUD:
    """Arcade-style heads-up display rendered with pure OpenCV."""

    FONT = cv2.FONT_HERSHEY_DUPLEX
    FONT_B = cv2.FONT_HERSHEY_SIMPLEX

    @staticmethod
    def panel(frame, x, y, w, h, bg=(15, 15, 35), alpha=0.72):
        """Semi-transparent panel with neon border."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), bg, -1)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (70, 190, 255), 1)

    @staticmethod
    def text(frame, t, pos, scale, color, thickness=2):
        """Text with drop shadow."""
        x, y = pos
        cv2.putText(frame, t, (x + 2, y + 2), HUD.FONT, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, t, pos, HUD.FONT, scale, color, thickness, cv2.LINE_AA)

    @staticmethod
    def hearts(frame, lives, x, y):
        """Draw 3 heart icons for the lives display."""
        on  = (80, 80, 255)
        off = (40, 40, 80)
        for i in range(3):
            cx = x + i * 36
            c = on if i < lives else off
            cv2.circle(frame, (cx - 6, y), 8, c, -1)
            cv2.circle(frame, (cx + 6, y), 8, c, -1)
            pts = np.array([[cx - 14, y + 4], [cx + 14, y + 4], [cx, y + 18]], np.int32)
            cv2.fillPoly(frame, [pts], c)

    @staticmethod
    def render(frame, state, fps):
        """Draw in-game HUD elements."""
        h, w = frame.shape[:2]

        # Score (top-left)
        HUD.panel(frame, 10, 10, 215, 75)
        HUD.text(frame, "SCORE", (22, 36), 0.55, (140, 210, 255), 1)
        HUD.text(frame, str(state.score), (22, 70), 1.3, (0, 255, 170), 2)

        # Lives (top-right)
        HUD.panel(frame, w - 158, 10, 148, 75)
        HUD.text(frame, "LIVES", (w - 146, 36), 0.55, (140, 210, 255), 1)
        HUD.hearts(frame, state.lives, w - 126, 57)

        # Combo (top-center) — only if active
        if state.combo >= 2:
            cx = w // 2 - 80
            combo_color = (50, 50, 255) if state.combo >= 5 else (0, 190, 255)
            HUD.panel(frame, cx, 10, 160, 58)
            HUD.text(frame, f"COMBO x{state.combo}", (cx + 10, 48), 0.9, combo_color, 2)

        # FPS (bottom-left)
        fps_col = (0, 230, 100) if fps >= 28 else (0, 160, 255) if fps >= 20 else (0, 80, 255)
        cv2.putText(frame, f"FPS {fps:.0f}", (14, h - 14), HUD.FONT, 0.5, fps_col, 1, cv2.LINE_AA)

        # Difficulty tag (bottom-right)
        diff = state.difficulty
        if   diff < 1.5: dtag, dcol = "EASY",   (0, 220, 100)
        elif diff < 2.2: dtag, dcol = "MEDIUM",  (0, 200, 255)
        elif diff < 3.0: dtag, dcol = "HARD",    (0, 100, 255)
        else:            dtag, dcol = "INSANE",  (0, 0, 255)
        cv2.putText(frame, dtag, (w - 95, h - 14), HUD.FONT, 0.52, dcol, 1, cv2.LINE_AA)

        # Controls hint (bottom-center)
        cv2.putText(frame, "P=Pause  R=Restart  Q=Quit",
                    (w // 2 - 145, h - 14), HUD.FONT, 0.42, (100, 120, 160), 1, cv2.LINE_AA)

        # Pause overlay
        if state.paused:
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.52, frame, 0.48, 0, frame)
            HUD.text(frame, "PAUSED", (w // 2 - 100, h // 2 - 15), 2.5, (0, 200, 255), 3)
            HUD.text(frame, "Press P to Resume", (w // 2 - 150, h // 2 + 50), 0.9, (180, 200, 255), 1)

    @staticmethod
    def render_game_over(frame, state):
        """Full-screen game-over overlay with results panel."""
        h, w = frame.shape[:2]

        # Darken background
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.76, frame, 0.24, 0, frame)

        # Center panel
        pw, ph = 480, 370
        px, py = w // 2 - pw // 2, h // 2 - ph // 2
        HUD.panel(frame, px, py, pw, ph, (8, 8, 28), 0.92)
        # Double neon border
        cv2.rectangle(frame, (px - 2, py - 2), (px + pw + 2, py + ph + 2), (0, 140, 255), 2)
        cv2.rectangle(frame, (px - 5, py - 5), (px + pw + 5, py + ph + 5), (0, 60, 140), 1)

        # Title
        title = "KABOOM!" if state.bomb_hit else "GAME OVER"
        tcol  = (0, 0, 255) if state.bomb_hit else (0, 100, 255)
        title_x = w // 2 - len(title) * 22
        HUD.text(frame, title, (title_x, py + 68), 2.2, tcol, 3)

        # Stats table
        stats = [
            ("SCORE",     str(state.score),          (0, 255, 180)),
            ("MAX COMBO", f"x{state.max_combo}",     (0, 200, 255)),
            ("SLICED",    str(state.total_sliced),    (80, 255, 80)),
            ("MISSED",    str(state.total_missed),    (80, 80, 255)),
        ]
        line_y = py + 125
        for label, val, col in stats:
            HUD.text(frame, label + ":", (px + 40, line_y), 0.75, (170, 175, 210), 1)
            HUD.text(frame, val, (px + 265, line_y), 0.88, col, 2)
            line_y += 48

        # Bottom prompts
        HUD.text(frame, "R = Restart     Q = Quit",
                 (w // 2 - 160, py + ph - 28), 0.82, (190, 210, 255), 1)

    @staticmethod
    def render_hint(frame):
        """First-run hint to raise index finger."""
        h, w = frame.shape[:2]
        HUD.panel(frame, w // 2 - 210, h - 72, 420, 55, (10, 18, 38), 0.82)
        HUD.text(frame, "Raise your INDEX FINGER to slice!",
                 (w // 2 - 200, h - 37), 0.72, (0, 220, 190), 1)


# =============================================================================
# HAND TRACKER
# =============================================================================
class HandTracker:
    """
    Thin wrapper around MediaPipe Hands.
    Extracts index fingertip (landmark 8) in pixel coordinates.
    The frame must already be flipped horizontally before passing in,
    so returned coordinates are in mirrored/natural space.
    """

    INDEX_FINGER_TIP = 8  # MediaPipe landmark index for index fingertip

    def __init__(self):
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.62,
            min_tracking_confidence=0.55,
        )

    def get_fingertip(self, bgr_frame):
        """
        Process a BGR frame and return (x, y) pixel coords of the index
        fingertip, or (None, None) if no hand is detected.
        """
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            return None, None

        lm = results.multi_hand_landmarks[0].landmark[self.INDEX_FINGER_TIP]
        return int(lm.x * w), int(lm.y * h)

    def release(self):
        self._hands.close()


# =============================================================================
# BACKGROUND RENDERER
# =============================================================================
def draw_background(frame, frame_idx):
    """
    Simple animated dark gradient background with subtle moving stars.
    Applied BEFORE fruits/HUD so everything renders on top.
    """
    h, w = frame.shape[:2]

    # Apply a dark tint overlay blended with the webcam feed
    dark = np.zeros_like(frame)
    cv2.addWeighted(dark, 0.35, frame, 0.65, 0, frame)

    # Subtle vignette (darken edges)
    vignette = np.zeros((h, w), dtype=np.float32)
    cx, cy = w // 2, h // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
    max_dist = math.sqrt(cx**2 + cy**2)
    vignette = (dist / max_dist) * 0.55  # 0 center → 0.55 edges
    vignette_bgr = (vignette[:, :, np.newaxis] * np.array([0, 0, 0])).astype(np.uint8)

    mask = (vignette * 255).astype(np.uint8)
    vig_overlay = np.zeros_like(frame)
    frame_copy = frame.copy()
    cv2.addWeighted(vig_overlay, 1.0, frame_copy, 1.0, 0, frame)
    # Cheaper vignette: just darken corners via a rectangle blend
    for margin in [0, 20]:
        alpha_v = 0.08
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (w, margin), (0, 0, 0), -1)
        cv2.rectangle(ov, (0, h - margin), (w, h), (0, 0, 0), -1)
        cv2.rectangle(ov, (0, 0), (margin, h), (0, 0, 0), -1)
        cv2.rectangle(ov, (w - margin, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(ov, alpha_v, frame, 1.0 - alpha_v, 0, frame)


# =============================================================================
# MAIN GAME LOOP
# =============================================================================
def main():
    # ------------------------------------------------------------------
    # Open webcam
    # ------------------------------------------------------------------
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("\n[ERROR] Cannot open webcam.")
        print("  → Check that a webcam is connected and not in use by another app.")
        return

    # Request 720p; fall back gracefully
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, probe = cap.read()
    if not ret:
        print("[ERROR] Could not read from webcam.")
        cap.release()
        return

    SCREEN_H, SCREEN_W = probe.shape[:2]

    # ------------------------------------------------------------------
    # Init subsystems
    # ------------------------------------------------------------------
    tracker = HandTracker()
    state   = GameState(SCREEN_W, SCREEN_H)

    fps_buf     = deque(maxlen=30)
    prev_time   = time.time()
    hint_until  = time.time() + 5.0   # show control hint for 5 s
    frame_idx   = 0

    cv2.namedWindow("Fruit Ninja", cv2.WINDOW_NORMAL)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.03)
            continue

        # Mirror so movement feels natural
        frame = cv2.flip(frame, 1)
        frame_idx += 1

        # FPS
        now = time.time()
        dt  = now - prev_time
        prev_time = now
        if dt > 0:
            fps_buf.append(1.0 / dt)
        fps = sum(fps_buf) / len(fps_buf) if fps_buf else 30.0

        # Apply background darkening / vignette
        draw_background(frame, frame_idx)

        # ------------------------------------------------------------------
        # Hand tracking (skip if paused or game over)
        # ------------------------------------------------------------------
        finger_x, finger_y = None, None
        trail_velocity = 0.0

        if not state.game_over and not state.paused:
            finger_x, finger_y = tracker.get_fingertip(frame)

            if finger_x is not None:
                state.slash_trail.add(finger_x, finger_y)
                trail_velocity = state.slash_trail.velocity
                # Fingertip indicator
                cv2.circle(frame, (finger_x, finger_y), 12, (0, 255, 200), -1)
                cv2.circle(frame, (finger_x, finger_y), 16, (0, 180, 140), 2)

        # ------------------------------------------------------------------
        # Game logic update
        # ------------------------------------------------------------------
        state.update(finger_x, finger_y, trail_velocity)

        # ------------------------------------------------------------------
        # Rendering — order matters: fruits → trail → particles → HUD
        # ------------------------------------------------------------------
        for fruit in state.fruits:
            fruit.draw(frame)

        state.slash_trail.draw(frame)

        for p in state.particles:
            p.draw(frame)

        for popup in state.popups:
            popup.draw(frame)

        # HUD
        HUD.render(frame, state, fps)
        if now < hint_until and not state.game_over:
            HUD.render_hint(frame)
        if state.game_over:
            HUD.render_game_over(frame, state)

        # ------------------------------------------------------------------
        # Display
        # ------------------------------------------------------------------
        cv2.imshow("Fruit Ninja", frame)

        # ------------------------------------------------------------------
        # Keyboard input
        # ------------------------------------------------------------------
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):          # Q or ESC → quit
            break
        elif key in (ord('r'), ord('R')):             # R → restart
            state.reset()
            hint_until = time.time() + 3.0
        elif key in (ord('p'), ord('P')):             # P → pause/resume
            if not state.game_over:
                state.paused = not state.paused

        # Window close button
        try:
            if cv2.getWindowProperty("Fruit Ninja", cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    tracker.release()
    cap.release()
    cv2.destroyAllWindows()



# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    main()
