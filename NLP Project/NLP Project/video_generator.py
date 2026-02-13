"""
Video Generator — Image-Text-to-Video.

Generates an interview summary video from:
  - Interview report data (scores, feedback, strengths)
  - Performance charts (rendered as images)
  - Text overlays with animations
  
Uses PIL for frame rendering and moviepy for video assembly.
Produces MP4 video with animated text, score displays, and charts.
"""

from __future__ import annotations

import os
import json
import math
import tempfile
from datetime import datetime
from typing import Any

import numpy as np

PIL_AVAILABLE = False
Image: Any = None
ImageDraw: Any = None
ImageFont: Any = None
try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore[no-redef]
    PIL_AVAILABLE = True
except ImportError:
    pass

MOVIEPY_AVAILABLE = False
ImageClip: Any = None
concatenate_videoclips: Any = None
CompositeVideoClip: Any = None
TextClip: Any = None
ColorClip: Any = None
try:
    from moviepy.editor import (  # type: ignore[no-redef]
        ImageClip, concatenate_videoclips, CompositeVideoClip,
        TextClip, ColorClip
    )
    MOVIEPY_AVAILABLE = True
except ImportError:
    pass

# ── Output directory ──────────────────────────────────────────────────────────
VIDEO_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "video_output")
os.makedirs(VIDEO_OUTPUT_DIR, exist_ok=True)

# ── Video settings ────────────────────────────────────────────────────────────
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
FPS = 24
BG_COLOR = (16, 22, 34)         # Dark background (#101622)
PRIMARY_COLOR = (19, 91, 236)    # Blue (#135bec)
ACCENT_COLOR = (249, 245, 6)     # Yellow (#f9f506)
TEXT_COLOR = (226, 232, 240)     # Light text (#e2e8f0)
SUCCESS_COLOR = (16, 185, 129)   # Emerald (#10b981)
WARNING_COLOR = (245, 158, 11)   # Amber (#f59e0b)
DANGER_COLOR = (239, 68, 68)     # Red (#ef4444)


def generate_interview_video(report: dict, candidate_name: str = "Candidate",
                              role: str = "Software Engineer",
                              rl_summary: dict | None = None) -> dict:
    """
    Generate an interview summary video (Image-Text-to-Video).
    
    Creates a multi-scene video with:
    1. Title card with candidate info
    2. Overall score animation
    3. Category breakdown
    4. Strengths & improvements
    5. RL performance chart (if available)
    6. Final recommendation
    
    Args:
        report: Interview report dict from AI
        candidate_name: Candidate's name
        role: Job role
        rl_summary: Optional RL session summary
        
    Returns:
        Dict with video file path and metadata
    """
    if not PIL_AVAILABLE:
        return {"success": False, "error": "Pillow (PIL) is required. Run: pip install Pillow"}

    try:
        frames_dir = tempfile.mkdtemp()
        all_frames = []

        # Scene 1: Title Card (3 seconds = 72 frames)
        title_frames = _render_title_scene(
            candidate_name, role, report, frames_dir, duration_sec=3
        )
        all_frames.extend(title_frames)

        # Scene 2: Overall Score (3 seconds)
        score_frames = _render_score_scene(
            report, frames_dir, duration_sec=3, start_frame=len(all_frames)
        )
        all_frames.extend(score_frames)

        # Scene 3: Categories (4 seconds)
        category_frames = _render_categories_scene(
            report, frames_dir, duration_sec=4, start_frame=len(all_frames)
        )
        all_frames.extend(category_frames)

        # Scene 4: Strengths & Improvements (3 seconds)
        feedback_frames = _render_feedback_scene(
            report, frames_dir, duration_sec=3, start_frame=len(all_frames)
        )
        all_frames.extend(feedback_frames)

        # Scene 5: RL Performance (3 seconds, if data available)
        if rl_summary and rl_summary.get("performance_history"):
            rl_frames = _render_rl_scene(
                rl_summary, frames_dir, duration_sec=3, start_frame=len(all_frames)
            )
            all_frames.extend(rl_frames)

        # Scene 6: Final Recommendation (2 seconds)
        final_frames = _render_final_scene(
            report, candidate_name, frames_dir, duration_sec=2, start_frame=len(all_frames)
        )
        all_frames.extend(final_frames)

        # Assemble video
        output_path = os.path.join(
            VIDEO_OUTPUT_DIR,
            f"interview_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        )

        if MOVIEPY_AVAILABLE:
            # Use moviepy for proper MP4 encoding
            clips = []
            for frame_path in all_frames:
                clip = ImageClip(frame_path).set_duration(1.0 / FPS)
                clips.append(clip)
            
            video = concatenate_videoclips(clips, method="compose")
            video.write_videofile(output_path, fps=FPS, codec="libx264",
                                  audio=False, logger=None)
        else:
            # Fallback: create animated GIF
            output_path = output_path.replace(".mp4", ".gif")
            pil_frames = [Image.open(f) for f in all_frames]
            # Sample every 3rd frame for smaller GIF
            sampled = pil_frames[::3]
            if sampled:
                sampled[0].save(
                    output_path, save_all=True, append_images=sampled[1:],
                    duration=int(3000 / FPS), loop=0, optimize=True
                )

        # Cleanup temp frames
        for f in all_frames:
            try:
                os.remove(f)
            except Exception:
                pass
        try:
            os.rmdir(frames_dir)
        except Exception:
            pass

        total_duration = len(all_frames) / FPS
        file_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0

        return {
            "success": True,
            "file_path": output_path,
            "filename": os.path.basename(output_path),
            "duration_seconds": round(total_duration, 1),
            "total_frames": len(all_frames),
            "file_size_bytes": file_size,
            "format": "mp4" if MOVIEPY_AVAILABLE else "gif",
            "resolution": f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        }

    except Exception as e:
        return {"success": False, "error": f"Video generation failed: {str(e)}"}


# ═══════════════════════════════════════════════════════════════════════════════
# SCENE RENDERERS
# ═══════════════════════════════════════════════════════════════════════════════

def _get_font(size: int = 24, bold: bool = False):
    """Get a font — uses default if custom fonts unavailable."""
    try:
        font_name = "arialbd.ttf" if bold else "arial.ttf"
        return ImageFont.truetype(font_name, size)
    except Exception:
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except Exception:
            return ImageFont.load_default()


def _render_title_scene(name, role, report, frames_dir, duration_sec=3) -> list:
    """Scene 1: Animated title card."""
    num_frames = int(FPS * duration_sec)
    frame_paths = []

    for i in range(num_frames):
        progress = i / num_frames  # 0 to 1
        img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)

        # Animated gradient stripe
        stripe_width = int(VIDEO_WIDTH * min(progress * 2, 1.0))
        draw.rectangle([0, 0, stripe_width, 8], fill=PRIMARY_COLOR)
        draw.rectangle([VIDEO_WIDTH - stripe_width, VIDEO_HEIGHT - 8, VIDEO_WIDTH, VIDEO_HEIGHT], fill=ACCENT_COLOR)

        # PrepAI logo
        alpha = min(progress * 3, 1.0)  # Fade in
        if alpha > 0.3:
            font_logo = _get_font(48, bold=True)
            draw.text((VIDEO_WIDTH // 2 - 80, 80), "⚡ PrepAI", fill=ACCENT_COLOR, font=font_logo)

        # Title text (slide in)
        if progress > 0.2:
            slide = min((progress - 0.2) * 2.5, 1.0)
            y_offset = int(250 + (1 - slide) * 50)
            
            font_title = _get_font(56, bold=True)
            draw.text((VIDEO_WIDTH // 2 - 300, y_offset), "Interview Summary", fill=TEXT_COLOR, font=font_title)

            font_sub = _get_font(28)
            draw.text((VIDEO_WIDTH // 2 - 200, y_offset + 80), f"Candidate: {name}", fill=TEXT_COLOR, font=font_sub)
            draw.text((VIDEO_WIDTH // 2 - 200, y_offset + 120), f"Role: {role}", fill=(148, 163, 184), font=font_sub)
            draw.text((VIDEO_WIDTH // 2 - 200, y_offset + 160),
                       f"Date: {datetime.now().strftime('%B %d, %Y')}", fill=(100, 116, 139), font=_get_font(22))

        # Save frame
        path = os.path.join(frames_dir, f"frame_{len(frame_paths):05d}.png")
        img.save(path)
        frame_paths.append(path)

    return frame_paths


def _render_score_scene(report, frames_dir, duration_sec=3, start_frame=0) -> list:
    """Scene 2: Animated overall score display."""
    num_frames = int(FPS * duration_sec)
    frame_paths = []
    overall_score = report.get("overall_score", 0)
    recommendation = report.get("hire_recommendation", "N/A")

    for i in range(num_frames):
        progress = i / num_frames
        img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)

        # Top bar
        draw.rectangle([0, 0, VIDEO_WIDTH, 8], fill=PRIMARY_COLOR)

        # Section title
        font_section = _get_font(36, bold=True)
        draw.text((100, 60), "📊 Overall Performance", fill=TEXT_COLOR, font=font_section)

        # Animated score counter
        displayed_score = min(overall_score, overall_score * min(progress * 2, 1.0))
        
        # Score circle
        cx, cy = VIDEO_WIDTH // 2, 320
        radius = 120
        
        # Background circle
        for angle in range(360):
            rad = math.radians(angle)
            x = cx + int(radius * math.cos(rad))
            y = cy + int(radius * math.sin(rad))
            draw.ellipse([x-2, y-2, x+2, y+2], fill=(30, 41, 59))

        # Score arc
        score_angle = int(360 * (displayed_score / 10))
        color = SUCCESS_COLOR if overall_score >= 7 else WARNING_COLOR if overall_score >= 5 else DANGER_COLOR
        for angle in range(-90, -90 + score_angle):
            rad = math.radians(angle)
            for r in range(radius - 8, radius + 1):
                x = cx + int(r * math.cos(rad))
                y = cy + int(r * math.sin(rad))
                if 0 <= x < VIDEO_WIDTH and 0 <= y < VIDEO_HEIGHT:
                    draw.point((x, y), fill=color)

        # Score number
        font_score = _get_font(72, bold=True)
        score_text = f"{displayed_score:.1f}"
        draw.text((cx - 60, cy - 45), score_text, fill=TEXT_COLOR, font=font_score)
        font_of = _get_font(24)
        draw.text((cx - 15, cy + 40), "/ 10", fill=(148, 163, 184), font=font_of)

        # Recommendation badge
        if progress > 0.5:
            rec_color = SUCCESS_COLOR if "Hire" in recommendation and "No" not in recommendation else \
                        WARNING_COLOR if "Lean" in recommendation else DANGER_COLOR
            badge_y = 520
            draw.rounded_rectangle([VIDEO_WIDTH//2 - 150, badge_y, VIDEO_WIDTH//2 + 150, badge_y + 50],
                                    radius=25, fill=rec_color)
            font_rec = _get_font(22, bold=True)
            draw.text((VIDEO_WIDTH//2 - 80, badge_y + 12), recommendation, fill=(255, 255, 255), font=font_rec)

        # Summary text
        if progress > 0.6:
            summary = report.get("summary", "")[:120]
            font_summary = _get_font(18)
            draw.text((100, 600), summary, fill=(148, 163, 184), font=font_summary)

        path = os.path.join(frames_dir, f"frame_{start_frame + len(frame_paths):05d}.png")
        img.save(path)
        frame_paths.append(path)

    return frame_paths


def _render_categories_scene(report, frames_dir, duration_sec=4, start_frame=0) -> list:
    """Scene 3: Category scores with animated bars."""
    num_frames = int(FPS * duration_sec)
    frame_paths = []
    categories = report.get("categories", [])[:6]

    bar_colors = [PRIMARY_COLOR, SUCCESS_COLOR, (139, 92, 246), WARNING_COLOR, (236, 72, 153), (6, 182, 212)]

    for i in range(num_frames):
        progress = i / num_frames
        img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)

        draw.rectangle([0, 0, VIDEO_WIDTH, 8], fill=PRIMARY_COLOR)

        font_section = _get_font(36, bold=True)
        draw.text((100, 60), "📈 Category Breakdown", fill=TEXT_COLOR, font=font_section)

        y_start = 140
        bar_height = 40
        bar_spacing = 75
        max_bar_width = 700

        for idx, cat in enumerate(categories):
            y = y_start + idx * bar_spacing
            cat_name = cat.get("name", "Category")[:30]
            cat_score = cat.get("score", 0)
            bar_color = bar_colors[idx % len(bar_colors)]

            # Staggered animation
            delay = idx * 0.1
            cat_progress = max(0, min(1, (progress - delay) * 2))

            # Category label
            font_label = _get_font(18, bold=True)
            draw.text((100, y), cat_name, fill=TEXT_COLOR, font=font_label)

            # Background bar
            bar_y = y + 28
            draw.rounded_rectangle([100, bar_y, 100 + max_bar_width, bar_y + bar_height],
                                    radius=6, fill=(30, 41, 59))

            # Animated fill
            fill_width = int(max_bar_width * (cat_score / 10) * cat_progress)
            if fill_width > 0:
                draw.rounded_rectangle([100, bar_y, 100 + fill_width, bar_y + bar_height],
                                        radius=6, fill=bar_color)

            # Score text
            font_score_small = _get_font(20, bold=True)
            draw.text((820, bar_y + 8), f"{cat_score}/10", fill=TEXT_COLOR, font=font_score_small)

        path = os.path.join(frames_dir, f"frame_{start_frame + len(frame_paths):05d}.png")
        img.save(path)
        frame_paths.append(path)

    return frame_paths


def _render_feedback_scene(report, frames_dir, duration_sec=3, start_frame=0) -> list:
    """Scene 4: Strengths and improvements."""
    num_frames = int(FPS * duration_sec)
    frame_paths = []
    strengths = report.get("strengths", [])[:3]
    improvements = report.get("improvements", [])[:3]

    for i in range(num_frames):
        progress = i / num_frames
        img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)

        draw.rectangle([0, 0, VIDEO_WIDTH, 8], fill=PRIMARY_COLOR)

        # Strengths (left)
        font_section = _get_font(30, bold=True)
        draw.text((80, 60), "💪 Strengths", fill=SUCCESS_COLOR, font=font_section)

        font_item = _get_font(18)
        for idx, s in enumerate(strengths):
            delay = idx * 0.15
            alpha = max(0, min(1, (progress - delay) * 3))
            if alpha > 0:
                y = 130 + idx * 80
                draw.text((100, y), f"✅ {s[:55]}", fill=TEXT_COLOR, font=font_item)

        # Improvements (right)
        draw.text((680, 60), "🎯 Improvements", fill=WARNING_COLOR, font=font_section)

        for idx, imp in enumerate(improvements):
            delay = 0.3 + idx * 0.15
            alpha = max(0, min(1, (progress - delay) * 3))
            if alpha > 0:
                y = 130 + idx * 80
                draw.text((700, y), f"🔸 {imp[:55]}", fill=TEXT_COLOR, font=font_item)

        # Divider
        draw.line([(VIDEO_WIDTH // 2, 50), (VIDEO_WIDTH // 2, VIDEO_HEIGHT - 50)],
                   fill=(51, 65, 85), width=2)

        # Detailed feedback at bottom
        if progress > 0.5:
            feedback = report.get("detailed_feedback", "")[:200]
            font_feedback = _get_font(16)
            draw.text((80, 550), "💬 " + feedback, fill=(148, 163, 184), font=font_feedback)

        path = os.path.join(frames_dir, f"frame_{start_frame + len(frame_paths):05d}.png")
        img.save(path)
        frame_paths.append(path)

    return frame_paths


def _render_rl_scene(rl_summary, frames_dir, duration_sec=3, start_frame=0) -> list:
    """Scene 5: RL performance chart."""
    num_frames = int(FPS * duration_sec)
    frame_paths = []
    
    perf_history = rl_summary.get("performance_history", [])
    scores = [p["score"] for p in perf_history]
    difficulties = rl_summary.get("difficulty_history", [])

    diff_colors = {"easy": SUCCESS_COLOR, "medium": PRIMARY_COLOR,
                   "hard": WARNING_COLOR, "expert": DANGER_COLOR}

    for i in range(num_frames):
        progress = i / num_frames
        img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)

        draw.rectangle([0, 0, VIDEO_WIDTH, 8], fill=PRIMARY_COLOR)

        font_section = _get_font(30, bold=True)
        draw.text((100, 50), "🧠 RL Adaptive Difficulty — Performance Chart", fill=TEXT_COLOR, font=font_section)

        # Chart area
        chart_x, chart_y = 150, 130
        chart_w, chart_h = 950, 400

        # Grid
        for gy in range(0, 101, 25):
            y = chart_y + chart_h - int(chart_h * gy / 100)
            draw.line([(chart_x, y), (chart_x + chart_w, y)], fill=(30, 41, 59), width=1)
            font_axis = _get_font(14)
            draw.text((chart_x - 40, y - 8), str(gy), fill=(100, 116, 139), font=font_axis)

        # Animated line chart
        if len(scores) > 1:
            visible_points = int(len(scores) * min(progress * 1.5, 1.0))
            point_spacing = chart_w / max(len(scores) - 1, 1)

            for j in range(min(visible_points, len(scores))):
                x = chart_x + int(j * point_spacing)
                y = chart_y + chart_h - int(chart_h * scores[j] / 100)

                # Difficulty color dot
                if j < len(difficulties):
                    dot_color = diff_colors.get(difficulties[j], PRIMARY_COLOR)
                else:
                    dot_color = PRIMARY_COLOR

                draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=dot_color)

                # Line to next point
                if j < visible_points - 1 and j + 1 < len(scores):
                    x2 = chart_x + int((j + 1) * point_spacing)
                    y2 = chart_y + chart_h - int(chart_h * scores[j + 1] / 100)
                    draw.line([(x, y), (x2, y2)], fill=TEXT_COLOR, width=2)

        # Legend
        legend_y = 570
        font_legend = _get_font(14, bold=True)
        for idx, (diff, color) in enumerate(diff_colors.items()):
            lx = 150 + idx * 200
            draw.ellipse([lx, legend_y, lx + 12, legend_y + 12], fill=color)
            draw.text((lx + 18, legend_y - 2), diff.upper(), fill=TEXT_COLOR, font=font_legend)

        # Stats
        font_stat = _get_font(16)
        draw.text((150, 620), f"Avg: {rl_summary.get('avg_performance', 0)}  |  "
                                f"Peak: {rl_summary.get('peak_performance', 0)}  |  "
                                f"Trend: {rl_summary.get('trend', 'N/A')}  |  "
                                f"Total Reward: {rl_summary.get('total_reward', 0)}",
                   fill=(148, 163, 184), font=font_stat)

        path = os.path.join(frames_dir, f"frame_{start_frame + len(frame_paths):05d}.png")
        img.save(path)
        frame_paths.append(path)

    return frame_paths


def _render_final_scene(report, name, frames_dir, duration_sec=2, start_frame=0) -> list:
    """Scene 6: Final recommendation card."""
    num_frames = int(FPS * duration_sec)
    frame_paths = []
    recommendation = report.get("hire_recommendation", "N/A")
    overall = report.get("overall_score", 0)

    rec_emoji = {
        "Strong Hire": "🌟", "Hire": "✅", "Lean Hire": "🤔",
        "Lean No Hire": "⚠️", "No Hire": "❌"
    }

    for i in range(num_frames):
        progress = i / num_frames
        img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)

        # Gradient bars
        draw.rectangle([0, 0, VIDEO_WIDTH, 8], fill=ACCENT_COLOR)
        draw.rectangle([0, VIDEO_HEIGHT - 8, VIDEO_WIDTH, VIDEO_HEIGHT], fill=PRIMARY_COLOR)

        # Center content (fade in)
        if progress > 0.1:
            font_emoji = _get_font(72)
            emoji = rec_emoji.get(recommendation, "📋")
            draw.text((VIDEO_WIDTH // 2 - 40, 180), emoji, fill=TEXT_COLOR, font=font_emoji)

            font_rec = _get_font(48, bold=True)
            draw.text((VIDEO_WIDTH // 2 - 200, 300), recommendation, fill=ACCENT_COLOR, font=font_rec)

            font_name = _get_font(28)
            draw.text((VIDEO_WIDTH // 2 - 150, 380), f"Candidate: {name}", fill=TEXT_COLOR, font=font_name)
            draw.text((VIDEO_WIDTH // 2 - 100, 420), f"Score: {overall}/10", fill=(148, 163, 184), font=font_name)

        # Footer
        if progress > 0.4:
            font_footer = _get_font(18)
            draw.text((VIDEO_WIDTH // 2 - 180, 560), "Generated by PrepAI — AI Interview Platform",
                       fill=(100, 116, 139), font=font_footer)
            draw.text((VIDEO_WIDTH // 2 - 120, 600),
                       datetime.now().strftime("%B %d, %Y at %I:%M %p"),
                       fill=(71, 85, 105), font=_get_font(16))

        path = os.path.join(frames_dir, f"frame_{start_frame + len(frame_paths):05d}.png")
        img.save(path)
        frame_paths.append(path)

    return frame_paths
