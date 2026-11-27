import numpy as np

# Week 44: Probabilistic Graphical Models - Hidden Markov Model & Viterbi from Scratch
# Author: Ing. Arturo Javier Borbon Rojas

print("🔮 Initializing Hidden Markov Model (Viterbi Decoding Engine)...")
print("-" * 65)

class HiddenMarkovModel:
    def __init__(self, states, observations, start_prob, trans_prob, emit_prob):
        self.states = states
        self.observations = observations
        self.n_states = len(states)
        
        # Add tiny epsilon to avoid log(0)
        eps = 1e-12
        self.log_pi = np.log(np.array(start_prob) + eps) # Initial probabilities (pi)
        self.log_A = np.log(np.array(trans_prob) + eps)  # Transition matrix (A)
        self.log_B = np.log(np.array(emit_prob) + eps)   # Emission matrix (B)

    def viterbi(self, obs_sequence):
        """Finds the most probable sequence of hidden states using Dynamic Programming."""
        T = len(obs_sequence)
        
        # DP table storing max log-probabilities at each time step t for each state s
        dp = np.zeros((self.n_states, T))
        # Backpointer table to reconstruct the optimal hidden path
        backpointer = np.zeros((self.n_states, T), dtype=int)
        
        # 1. Initialization (t = 0)
        first_obs = obs_sequence[0]
        dp[:, 0] = self.log_pi + self.log_B[:, first_obs]
        
        # 2. Recursion (t = 1 to T-1)
        for t in range(1, T):
            obs = obs_sequence[t]
            for s in range(self.n_states):
                # Transition from all previous states to current state 's'
                # In log space, multiplication becomes addition
                trans_scores = dp[:, t - 1] + self.log_A[:, s]
                best_prev_state = np.argmax(trans_scores)
                
                dp[s, t] = trans_scores[best_prev_state] + self.log_B[s, obs]
                backpointer[s, t] = best_prev_state
                
        # 3. Termination: Find the best final state
        best_last_state = np.argmax(dp[:, T - 1])
        best_log_prob = dp[best_last_state, T - 1]
        
        # 4. Backtracking: Reconstruct the most likely hidden trajectory
        best_path_indices = [best_last_state]
        for t in range(T - 1, 0, -1):
            best_last_state = backpointer[best_last_state, t]
            best_path_indices.insert(0, best_last_state)
            
        best_path_names = [self.states[i] for i in best_path_indices]
        return best_path_names, np.exp(best_log_prob)

# --- Educational Scenario: Inferring Hidden Socio-Emotional States ---
# Hidden States (What we cannot directly see in the database)
hidden_states = ["Motivated", "Burnout", "Critical Risk"]

# Observable Emissions (What teachers record weekly)
# 0: High Engagement, 1: Missed Homework, 2: Absent / Failed Exam
obs_names = ["High Engagement", "Missed Homework", "Absent / Failed"]

# Initial State Probabilities (pi): Most students start the semester motivated
pi = [0.75, 0.20, 0.05]

# Transition Matrix (A): Probability of moving from state i to state j next week
A = [
    [0.80, 0.18, 0.02], # From Motivated -> [Motivated, Burnout, Critical]
    [0.15, 0.60, 0.25], # From Burnout   -> [Motivated, Burnout, Critical]
    [0.05, 0.15, 0.80]  # From Critical  -> [Motivated, Burnout, Critical]
]

# Emission Matrix (B): Probability of observing behavior k given hidden state i
B = [
    [0.85, 0.12, 0.03], # Motivated -> [High Eng., Missed HW, Absent]
    [0.20, 0.55, 0.25], # Burnout   -> [High Eng., Missed HW, Absent]
    [0.05, 0.25, 0.70]  # Critical  -> [High Eng., Missed HW, Absent]
]

hmm = HiddenMarkovModel(hidden_states, obs_names, pi, A, B)

# Observed 6-week academic record for a student
student_observations = [0, 0, 1, 1, 2, 2]

print("⚙️ Running Viterbi Dynamic Programming Decoder over 6 weeks of observations...")
inferred_states, path_prob = hmm.viterbi(student_observations)

print("-" * 65)
print("📊 HIDDEN STATE TRAJECTORY RECONSTRUCTION:")
for week, (obs_idx, state) in enumerate(zip(student_observations, inferred_states), 1):
    alert = "🚨" if state == "Critical Risk" else ("⚠️" if state == "Burnout" else "✅")
    print(f"   Week {week} | Observed: {obs_names[obs_idx]:<17} ➔ Inferred Hidden State: {alert} {state}")

print("-" * 65)
print(f"📐 Joint Sequence Probability: {path_prob:.6f}")