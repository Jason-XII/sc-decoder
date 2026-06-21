#!/usr/bin/env python3
"""
Pygame viewer for pre-rendered Clash Royale SC animations.

Controls:
  1-9      Switch direction
  A/D      Cycle animation (idle/run/attack)
  Left/Right  Step frame forward/back
  Space    Play/Pause
  +/-      Adjust playback speed
  C        Cycle character
  R        Toggle red team
  F        Toggle fullscreen
  H        Show/hide help
  Esc/Q    Quit

Usage:
  python sc_viewer.py                    # Default: knight
  python sc_viewer.py chr_archer        # Specific character
"""

import sys
import os
import json
import pygame
from sc_renderer import SCSpriteAnimator, DIRECTION_NAMES, set_sprites_dir
import sc_renderer


DEFAULT_CHARS = [
    'chr_knight', 'chr_archer', 'chr_giant', 'chr_pekka',
    'chr_minion', 'chr_skeleton', 'chr_barbarian', 'chr_musketeer',
    'chr_hog_rider', 'chr_wizard', 'chr_princess',
]

WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
BG_COLOR = (30, 30, 40)
TEXT_COLOR = (200, 200, 200)
HIGHLIGHT_COLOR = (255, 220, 100)


def discover_available_chars(sprites_dir=None):
    """Return pre-rendered characters that have pygame metadata."""
    root = sprites_dir or sc_renderer.SPRITES_DIR
    chars = []
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            meta = os.path.join(root, name, f'{name}_meta.json')
            if os.path.exists(meta):
                try:
                    with open(meta) as f:
                        data = json.load(f)
                    if data.get('animations'):
                        chars.append(name)
                except Exception:
                    continue
    return chars or DEFAULT_CHARS


class AnimationViewer:
    """Interactive pygame viewer for SC animations."""

    def __init__(self, char_id='chr_knight', sprites_dir=None):
        if sprites_dir:
            set_sprites_dir(sprites_dir)
        self.available_chars = discover_available_chars(sprites_dir)
        if char_id not in self.available_chars:
            self.available_chars.insert(0, char_id)

        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption(f'SC Animation Viewer - {char_id}')
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)
        self.show_help = True

        self.char_index = 0
        if char_id in self.available_chars:
            self.char_index = self.available_chars.index(char_id)

        self.load_character()
        self.reset_state()

    def load_character(self):
        """Load the current character's sprite sheets."""
        char_id = self.available_chars[self.char_index]
        try:
            self.animator = SCSpriteAnimator(char_id)
            self.char_id = char_id
            pygame.display.set_caption(f'SC Animation Viewer - {char_id}')
            print(f"Loaded: {char_id}")
            actions = self.animator.available_actions
            print(f"  Animations: {actions}")
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            print("Run: python sc_preprocess.py")
            sys.exit(1)

    def reset_state(self):
        """Reset animation state."""
        self.action_idx = 0
        self.direction = '3'  # Default: facing up-right
        self.frame_idx = 0
        self.team = self.current_action[1]
        self.playing = True
        self.speed = 1.0
        self.frame_timer = 0.0

    @property
    def current_action(self):
        """Get the current (action, team) key."""
        actions = self.animator.available_actions
        if self.action_idx < len(actions):
            return actions[self.action_idx]
        return actions[0] if actions else ('idle', 'blue')

    def ensure_valid_direction(self):
        """Use the first available direction when current one is unsupported."""
        action, team = self.current_action
        cfg = self.animator.animations.get((action, team))
        if not cfg:
            return
        dirs = cfg.get('direction_order') or []
        if dirs and self.direction not in dirs:
            self.direction = dirs[0]

    def ensure_valid_team(self):
        """Use the current animation's team when blue/red is not available."""
        action, team = self.current_action
        if (action, self.team) not in self.animator.animations:
            self.team = team

    def handle_input(self):
        """Process keyboard input. Returns False to quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:
                # Direction keys
                if event.key in (pygame.K_1, pygame.K_2, pygame.K_3,
                                 pygame.K_4, pygame.K_5, pygame.K_6,
                                 pygame.K_7, pygame.K_8, pygame.K_9):
                    self.direction = chr(event.key)
                elif event.key == pygame.K_0:
                    self.direction = '0'

                # Animation cycle
                elif event.key == pygame.K_a:
                    actions = self.animator.available_actions
                    self.action_idx = (self.action_idx - 1) % len(actions)
                    self.ensure_valid_team()
                    self.ensure_valid_direction()
                    self.frame_idx = 0
                    self.frame_timer = 0
                elif event.key == pygame.K_d:
                    actions = self.animator.available_actions
                    self.action_idx = (self.action_idx + 1) % len(actions)
                    self.ensure_valid_team()
                    self.ensure_valid_direction()
                    self.frame_idx = 0
                    self.frame_timer = 0

                # Frame stepping
                elif event.key == pygame.K_LEFT:
                    self.frame_idx = max(0, self.frame_idx - 1)
                    self.frame_timer = 0
                elif event.key == pygame.K_RIGHT:
                    num_frames = self.animator.get_num_frames(*self.current_action)
                    self.frame_idx = min(num_frames - 1, self.frame_idx + 1)
                    self.frame_timer = 0

                # Play/Pause
                elif event.key == pygame.K_SPACE:
                    self.playing = not self.playing

                # Speed control
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.speed = min(4.0, self.speed + 0.25)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.speed = max(0.25, self.speed - 0.25)

                # Character cycle
                elif event.key == pygame.K_c:
                    self.char_index = (self.char_index + 1) % len(self.available_chars)
                    self.load_character()
                    self.reset_state()

                # Team toggle
                elif event.key == pygame.K_r:
                    self.team = 'red' if self.team == 'blue' else 'blue'
                    # Check if red team animation exists
                    test_key = (self.current_action[0], self.team)
                    if test_key not in self.animator.animations:
                        self.ensure_valid_team()
                        print("  Requested team not available for this animation")

                # Display
                elif event.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()

                elif event.key == pygame.K_h:
                    self.show_help = not self.show_help

                # Quit
                elif event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return False

        return True

    def update(self, dt):
        """Advance animation state."""
        if not self.playing:
            return

        frame_rate = self.animator.get_frame_rate(*self.current_action)
        num_frames = self.animator.get_num_frames(*self.current_action)

        if frame_rate <= 0 or num_frames <= 1:
            return

        frame_duration = 1.0 / (frame_rate * self.speed)
        self.frame_timer += dt

        while self.frame_timer >= frame_duration:
            self.frame_timer -= frame_duration
            self.frame_idx = (self.frame_idx + 1) % num_frames

    def draw(self):
        """Render the current frame and UI overlay."""
        self.screen.fill(BG_COLOR)

        action, _ = self.current_action
        self.ensure_valid_team()
        self.ensure_valid_direction()
        frame = self.animator.get_frame(action, self.direction, self.frame_idx, self.team)

        if frame:
            # Center so the world origin anchor point is at screen center
            anchor_x, anchor_y = self.animator.get_anchor(action, self.team)
            fw, fh = frame.get_size()
            x = WINDOW_WIDTH // 2 - anchor_x
            y = WINDOW_HEIGHT // 2 - anchor_y
            self.screen.blit(frame, (x, y))

            # Draw origin crosshair
            cx, cy = WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2
            pygame.draw.line(self.screen, (255, 80, 80), (cx - 10, cy), (cx + 10, cy), 2)
            pygame.draw.line(self.screen, (255, 80, 80), (cx, cy - 10), (cx, cy + 10), 2)

        # Draw HUD
        self.draw_hud(action)

        if self.show_help:
            self.draw_help()

        pygame.display.flip()

    def draw_hud(self, action):
        """Draw the heads-up display with animation info."""
        y = 10

        # Top-left: character and animation info
        lines = [
            f"Character: {self.char_id}",
            f"Action: {action} | Team: {self.team}",
            f"Direction: {self.direction} ({DIRECTION_NAMES.get(self.direction, '?')})",
        ]
        num_frames = self.animator.get_num_frames(*self.current_action)
        frame_rate = self.animator.get_frame_rate(*self.current_action)
        lines.append(f"Frame: {self.frame_idx + 1}/{num_frames} | FPS: {frame_rate}")

        for line in lines:
            surf = self.font.render(line, True, TEXT_COLOR)
            self.screen.blit(surf, (10, y))
            y += 22

        # Top-right: playback info
        y = 10
        state = "PLAYING" if self.playing else "PAUSED"
        state_color = (100, 255, 100) if self.playing else (255, 100, 100)
        surf = self.font.render(state, True, state_color)
        self.screen.blit(surf, (WINDOW_WIDTH - surf.get_width() - 10, y))
        y += 22

        surf = self.font.render(f"Speed: {self.speed:.2f}x", True, TEXT_COLOR)
        self.screen.blit(surf, (WINDOW_WIDTH - surf.get_width() - 10, y))
        y += 22

        # FPS
        fps_text = f"Render: {int(self.clock.get_fps())} fps"
        surf = self.small_font.render(fps_text, True, (150, 150, 150))
        self.screen.blit(surf, (WINDOW_WIDTH - surf.get_width() - 10, y))

        # Bottom bar: frame timeline
        bar_y = WINDOW_HEIGHT - 30
        bar_w = WINDOW_WIDTH - 40
        bar_x = 20
        pygame.draw.rect(self.screen, (60, 60, 70), (bar_x, bar_y, bar_w, 4))
        if num_frames > 1:
            progress = self.frame_idx / (num_frames - 1) if num_frames > 1 else 0
            marker_x = bar_x + int(progress * bar_w)
            pygame.draw.circle(self.screen, HIGHLIGHT_COLOR, (marker_x, bar_y + 2), 5)

    def draw_help(self):
        """Draw help overlay."""
        help_lines = [
            "1-9: Direction  |  A/D: Animation",
            "← →: Frame  |  Space: Play/Pause",
            "+/-: Speed  |  C: Character  |  R: Team",
            "F: Fullscreen  |  H: Hide help  |  Esc: Quit",
        ]

        # Background
        max_w = max(self.small_font.size(line)[0] for line in help_lines) + 20
        total_h = len(help_lines) * 18 + 14
        bg = pygame.Surface((max_w, total_h))
        bg.set_alpha(180)
        bg.fill((0, 0, 0))
        self.screen.blit(bg, (10, WINDOW_HEIGHT - total_h - 40))

        y = WINDOW_HEIGHT - total_h - 35
        for line in help_lines:
            surf = self.small_font.render(line, True, (180, 180, 180))
            self.screen.blit(surf, (18, y))
            y += 18

    def run(self):
        """Main loop."""
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0  # dt in seconds

            running = self.handle_input()
            self.update(dt)
            self.draw()

        pygame.quit()


def main():
    char_id = 'chr_giant'
    sprites_dir = None

    args = sys.argv[1:]
    if '--sprites' in args:
        idx = args.index('--sprites')
        if idx + 1 < len(args):
            sprites_dir = args[idx + 1]
        del args[idx:idx + 2]

    available = discover_available_chars(sprites_dir)

    if len(args) > 0:
        char_id = args[0]
        if char_id not in available:
            print(f"Unknown character: {char_id}")
            print(f"Available: {available}")
            print("Run sc_preprocess.py first if the character hasn't been pre-rendered.")
            sys.exit(1)

    viewer = AnimationViewer(char_id, sprites_dir=sprites_dir)
    viewer.run()


if __name__ == '__main__':
    main()
