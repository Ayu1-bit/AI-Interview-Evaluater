"""
Reinforcement Learning Engine — Adaptive Interview Difficulty.

Uses a Q-learning inspired approach to dynamically adjust interview
question difficulty based on real-time candidate performance metrics.

States:  Candidate performance level (low / medium / high)
Actions: Question difficulty (easy / medium / hard / expert)
Rewards: Derived from NLP confidence score, sentiment, filler %, readability
"""

import random
import json
import os

# ── RL Configuration ──────────────────────────────────────────────────────────

# Difficulty levels (actions)
DIFFICULTY_LEVELS = ["easy", "medium", "hard", "expert"]

# Performance states
PERFORMANCE_STATES = ["struggling", "developing", "proficient", "excelling"]

# Learning parameters
LEARNING_RATE = 0.3      # α — how fast the agent learns
DISCOUNT_FACTOR = 0.8    # γ — importance of future rewards
EPSILON = 0.2            # ε — exploration rate (20% random actions)
EPSILON_DECAY = 0.95     # Decay exploration over time
MIN_EPSILON = 0.05       # Minimum exploration rate


class AdaptiveInterviewer:
    """
    RL agent that adapts interview difficulty based on candidate performance.
    
    Uses epsilon-greedy Q-learning:
    - Observes candidate performance (NLP metrics)
    - Selects question difficulty (action)
    - Receives reward based on performance improvement
    - Updates Q-table to learn optimal difficulty progression
    """

    def __init__(self):
        # Q-table: state → action → value
        self.q_table = self._initialize_q_table()
        
        # Current episode tracking
        self.current_state = "developing"       # Initial assumed state
        self.current_difficulty = "medium"       # Start at medium
        self.epsilon = EPSILON
        
        # Performance history for reward calculation
        self.performance_history = []
        self.difficulty_history = []
        self.reward_history = []
        self.q_table_snapshots = []
        
        # Running metrics
        self.total_reward = 0
        self.episode_count = 0

    def _initialize_q_table(self) -> dict:
        """Initialize Q-table with slight bias toward appropriate difficulties."""
        q_table = {}
        for state in PERFORMANCE_STATES:
            q_table[state] = {}
            for action in DIFFICULTY_LEVELS:
                # Small initial bias: match difficulty to performance
                if state == "struggling" and action == "easy":
                    q_table[state][action] = 2.0
                elif state == "developing" and action == "medium":
                    q_table[state][action] = 2.0
                elif state == "proficient" and action == "hard":
                    q_table[state][action] = 2.0
                elif state == "excelling" and action == "expert":
                    q_table[state][action] = 2.0
                else:
                    q_table[state][action] = 0.0
        return q_table

    def observe_performance(self, nlp_analysis: dict) -> dict:
        """
        Observe candidate performance from NLP analysis and compute reward.
        
        Args:
            nlp_analysis: Dict from nlp_middleware.analyze_response()
            
        Returns:
            Dict with state, reward, difficulty adjustment info
        """
        # Extract metrics
        confidence = nlp_analysis.get("confidence_score", 50)
        sentiment = nlp_analysis.get("sentiment", {})
        fillers = nlp_analysis.get("fillers", {})
        readability = nlp_analysis.get("readability", {})
        word_count = nlp_analysis.get("word_count", 0)

        # Calculate composite performance score (0-100)
        performance_score = self._calculate_performance_score(
            confidence, sentiment, fillers, readability, word_count
        )

        # Map to state
        new_state = self._score_to_state(performance_score)
        
        # Calculate reward
        reward = self._calculate_reward(performance_score, new_state)
        
        # Q-learning update
        self._update_q_value(self.current_state, self.current_difficulty, reward, new_state)
        
        # Track history
        self.performance_history.append({
            "score": performance_score,
            "state": new_state,
            "confidence": confidence,
            "sentiment_label": sentiment.get("label", "neutral"),
            "filler_pct": fillers.get("percentage", 0),
        })
        self.reward_history.append(reward)
        self.total_reward += reward
        self.episode_count += 1

        # Decay epsilon (less exploration over time)
        self.epsilon = max(MIN_EPSILON, self.epsilon * EPSILON_DECAY)

        # Transition state
        old_state = self.current_state
        self.current_state = new_state

        return {
            "performance_score": round(performance_score, 1),
            "state": new_state,
            "previous_state": old_state,
            "reward": round(reward, 2),
            "total_reward": round(self.total_reward, 2),
            "epsilon": round(self.epsilon, 3),
            "episode": self.episode_count,
        }

    def select_difficulty(self) -> dict:
        """
        Select next question difficulty using epsilon-greedy policy.
        
        Returns:
            Dict with selected difficulty and reasoning
        """
        state = self.current_state

        # Epsilon-greedy action selection
        if random.random() < self.epsilon:
            # Exploration: random difficulty
            action = random.choice(DIFFICULTY_LEVELS)
            method = "exploration"
        else:
            # Exploitation: best known action for current state
            state_q_values = self.q_table[state]
            max_q = max(state_q_values.values())
            # Break ties randomly
            best_actions = [a for a, q in state_q_values.items() if q == max_q]
            action = random.choice(best_actions)
            method = "exploitation"

        self.current_difficulty = action
        self.difficulty_history.append(action)

        # Get Q-values for transparency
        q_values = {a: round(q, 2) for a, q in self.q_table[state].items()}

        return {
            "difficulty": action,
            "method": method,
            "state": state,
            "q_values": q_values,
            "epsilon": round(self.epsilon, 3),
            "reasoning": self._get_reasoning(state, action, method),
        }

    def _calculate_performance_score(self, confidence, sentiment, fillers, readability, word_count) -> float:
        """Composite performance score from NLP metrics."""
        score = 0.0

        # Confidence contributes 40%
        score += confidence * 0.4

        # Sentiment contribution (15%)
        polarity = sentiment.get("polarity", 0)
        if polarity > 0:
            score += 15
        elif polarity < -0.3:
            score -= 5
        else:
            score += 8

        # Filler penalty (15%)
        filler_pct = fillers.get("percentage", 0)
        if filler_pct < 2:
            score += 15
        elif filler_pct < 5:
            score += 10
        elif filler_pct < 10:
            score += 5
        else:
            score -= 5

        # Readability (15%)
        grade = readability.get("grade", "Brief")
        grade_scores = {"Clear": 15, "Concise": 12, "Complex": 6, "Brief": 4, "N/A": 0}
        score += grade_scores.get(grade, 8)

        # Word count bonus (15%) — reward substantive answers
        if word_count > 80:
            score += 15
        elif word_count > 40:
            score += 12
        elif word_count > 20:
            score += 8
        elif word_count > 10:
            score += 4

        return max(0, min(100, score))

    def _score_to_state(self, score: float) -> str:
        """Map performance score to discrete state."""
        if score >= 75:
            return "excelling"
        elif score >= 55:
            return "proficient"
        elif score >= 35:
            return "developing"
        else:
            return "struggling"

    def _calculate_reward(self, performance_score: float, new_state: str) -> float:
        """
        Calculate reward based on:
        - Absolute performance (higher = better)
        - Improvement from previous (getting better = bonus)
        - Appropriate difficulty matching
        """
        reward = 0.0

        # Base reward from performance
        reward += (performance_score - 50) / 10  # Range: -5 to +5

        # Improvement bonus
        if len(self.performance_history) > 0:
            prev_score = self.performance_history[-1]["score"]
            improvement = performance_score - prev_score
            reward += improvement / 15  # Scaled improvement bonus

        # Difficulty matching bonus (zone of proximal development)
        difficulty_idx = DIFFICULTY_LEVELS.index(self.current_difficulty)
        state_idx = PERFORMANCE_STATES.index(new_state)
        
        # Reward when difficulty is close to (or slightly above) performance
        gap = difficulty_idx - state_idx
        if gap == 0:
            reward += 2.0   # Perfect match
        elif gap == 1:
            reward += 1.5   # Slightly challenging (ideal for growth)
        elif gap == -1:
            reward += 0.5   # Slightly easy (confidence building)
        else:
            reward -= 1.0   # Too far apart (boring or overwhelming)

        return reward

    def _update_q_value(self, state: str, action: str, reward: float, new_state: str):
        """Q-learning update: Q(s,a) ← Q(s,a) + α[r + γ·max_a'Q(s',a') - Q(s,a)]"""
        current_q = self.q_table[state][action]
        max_future_q = max(self.q_table[new_state].values())
        
        new_q = current_q + LEARNING_RATE * (
            reward + DISCOUNT_FACTOR * max_future_q - current_q
        )
        
        self.q_table[state][action] = new_q

        # Snapshot for visualization
        self.q_table_snapshots.append({
            "episode": self.episode_count,
            "state": state,
            "action": action,
            "old_q": round(current_q, 3),
            "new_q": round(new_q, 3),
            "reward": round(reward, 3),
        })

    def _get_reasoning(self, state: str, action: str, method: str) -> str:
        """Human-readable reasoning for difficulty selection."""
        reasons = {
            ("struggling", "easy"): "Providing easier questions to build confidence and foundation.",
            ("struggling", "medium"): "Gently challenging to encourage growth from current level.",
            ("struggling", "hard"): "Testing resilience with a stretch question.",
            ("struggling", "expert"): "Exploring with an advanced question to gauge ceiling.",
            ("developing", "easy"): "Reinforcing fundamentals before advancing.",
            ("developing", "medium"): "Matching current level for steady progress.",
            ("developing", "hard"): "Pushing toward proficiency with challenging questions.",
            ("developing", "expert"): "Stretch goal to assess potential.",
            ("proficient", "easy"): "Confidence-building round after strong performance.",
            ("proficient", "medium"): "Maintaining momentum at comfortable level.",
            ("proficient", "hard"): "Advancing difficulty to match strong performance.",
            ("proficient", "expert"): "Testing expert-level knowledge and depth.",
            ("excelling", "easy"): "Brief cooldown before next challenge.",
            ("excelling", "medium"): "Stepping back to broaden coverage.",
            ("excelling", "hard"): "Maintaining high-level challenge.",
            ("excelling", "expert"): "Maximum challenge for top-performing candidate.",
        }
        
        base = reasons.get((state, action), f"Selected {action} difficulty for {state} candidate.")
        if method == "exploration":
            base += " (RL exploration — trying new strategy)"
        return base

    def get_difficulty_prompt_modifier(self) -> str:
        """
        Returns a prompt modifier to inject into the AI system prompt
        based on current RL-selected difficulty.
        """
        modifiers = {
            "easy": (
                "DIFFICULTY: EASY — Ask straightforward, foundational questions. "
                "Be encouraging. Accept brief answers. Focus on basic concepts."
            ),
            "medium": (
                "DIFFICULTY: MEDIUM — Ask standard interview-level questions. "
                "Expect reasonable depth. Ask one follow-up if answer is shallow."
            ),
            "hard": (
                "DIFFICULTY: HARD — Ask in-depth, challenging questions. "
                "Expect detailed answers with examples. Push for edge cases and trade-offs."
            ),
            "expert": (
                "DIFFICULTY: EXPERT — Ask complex, multi-layered questions. "
                "Expect system-level thinking, architectural trade-offs, and novel approaches. "
                "Challenge assumptions and probe deeply."
            ),
        }
        return modifiers.get(self.current_difficulty, modifiers["medium"])

    def get_session_summary(self) -> dict:
        """Get complete RL session summary for the report."""
        if not self.performance_history:
            return {"message": "No RL data collected yet."}

        scores = [p["score"] for p in self.performance_history]
        states = [p["state"] for p in self.performance_history]

        # Trend analysis
        if len(scores) >= 2:
            first_half = sum(scores[:len(scores)//2]) / max(len(scores)//2, 1)
            second_half = sum(scores[len(scores)//2:]) / max(len(scores) - len(scores)//2, 1)
            trend = "improving" if second_half > first_half + 3 else \
                    "declining" if second_half < first_half - 3 else "stable"
        else:
            trend = "insufficient_data"

        return {
            "total_episodes": self.episode_count,
            "total_reward": round(self.total_reward, 2),
            "avg_performance": round(sum(scores) / len(scores), 1),
            "peak_performance": round(max(scores), 1),
            "final_state": self.current_state,
            "final_difficulty": self.current_difficulty,
            "trend": trend,
            "performance_history": self.performance_history,
            "difficulty_history": self.difficulty_history,
            "reward_history": [round(r, 2) for r in self.reward_history],
            "q_table": {s: {a: round(q, 3) for a, q in actions.items()}
                        for s, actions in self.q_table.items()},
            "q_table_updates": self.q_table_snapshots[-10:],  # Last 10 updates
        }
