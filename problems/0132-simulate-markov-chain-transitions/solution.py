import torch

def simulate_markov_chain(transition_matrix: torch.Tensor, initial_state: int, num_steps: int) -> torch.Tensor:
    """Simulates a Markov Chain given a transition matrix, initial state, and number of steps.
    
    Parameters:
    transition_matrix : 2D torch.Tensor, transition probabilities where each row sums to 1.
    initial_state : int, starting state index.
    num_steps : int, number of steps to simulate.
    
    Returns:
    torch.Tensor, tensor of state indices over time, including the initial state.
    """
    ls = [initial_state]
    num_states = transition_matrix.shape[0]
    current_state = initial_state
    for i in range(num_steps):
        next_state = torch.multinomial( transition_matrix[current_state], num_samples = 1).item()
        ls.append(next_state)
        current_state = next_state
    return torch.tensor(ls)