#  Weekly Challenge 44: Probabilistic Graphical Models (HMM & Viterbi from Scratch)

##  Description
For Week 44, I implemented a **Hidden Markov Model (HMM)** paired with the **Viterbi Algorithm** entirely from scratch using pure NumPy and Dynamic Programming.

In educational data mining, the most decisive dropout factors—such as emotional burnout or depression—are often **hidden states** that do not appear directly in gradebooks. Teachers only see **observable emissions** (attendance, missed assignments, exam scores). An HMM bridges this gap by using conditional probability to infer the most likely sequence of invisible states that generated a student's observed academic trajectory.

## How it works (The Math)
An HMM is defined by $\lambda = (\pi, A, B)$:
* **Initial Probabilities ($\pi$):** The probability of starting in each hidden state.
* **Transition Matrix ($A$):** $a_{ij} = P(S_t = j \mid S_{t-1} = i)$, the probability of shifting between hidden states over time.
* **Emission Matrix ($B$):** $b_j(o_t) = P(O_t = o_t \mid S_t = j)$, the probability of observing a specific academic behavior given a hidden state.

To avoid evaluating all $N^T$ possible state sequences by brute force, the **Viterbi Algorithm** uses Dynamic Programming to find the optimal path in $O(T \cdot N^2)$ time:
$$\delta_t(j) = \max_{i} \left[ \delta_{t-1}(i) + \log a_{ij} \right] + \log b_j(o_t)$$

##  Technical Highlights
* **Log-Space Stability:** All probability multiplications are transformed into log-space additions to prevent floating-point underflow on long temporal sequences.
* **Backpointer Reconstruction:** Tracks optimal state transitions at every time step to cleanly backtrack and decode the student's hidden emotional progression.

##  Dependencies
* Python 3.14.3
* NumPy
