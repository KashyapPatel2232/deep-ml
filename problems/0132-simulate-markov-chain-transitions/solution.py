import numpy as np
def simulate_markov_chain(transition_matrix, initial_state, num_steps):
    # Your code here
    ls = [initial_state]
    num_states = transition_matrix.shape[0]
    current_state = initial_state
    for i in range(num_steps):
        next_state = np.random.choice(num_states, p= transition_matrix[current_state])
        ls.append(next_state)
        current_state = next_state
    return ls
