import numpy as np

class Weight_Scheduler():
    def __init__(self, args):
        if args.scheduler_func == "sin":
            self.alphas = sine_schedule(args.epochs, args.alpha_start, args.alpha_end)
            self.betas = sine_schedule(args.epochs, args.beta_start, args.beta_end)
        elif args.scheduler_func == "linear":
            self.alphas = np.linspace(args.alpha_start, args.alpha_end, args.epochs, endpoint=True)
            self.betas = np.linspace(args.beta_start, args.beta_end, args.epochs, endpoint=True)
        else:
            raise ValueError(f"Unknown scheduler function: {args.scheduler_func}. Use 'sin' or 'linear'.")
        # print(f"Alpha: ", [round(a,3) for a in self.alphas], "\nBeta: ", [round(b,3) for b in self.betas])
        assert len(self.alphas) == len(self.betas), "Alpha and beta schedules must be of the same length."
        self.counter = 0
    
    def next(self):
        alpha = self.alphas[self.counter]
        beta = self.betas[self.counter]
        self.counter += 1
        return alpha, beta
    
def sine_schedule(epochs, begin, end):
    """
    Computes a smooth sine-like curve starting at 'begin' and ending at 'end' over 'epochs' steps.
    """
    x = np.linspace(-np.pi / 2, np.pi / 2, epochs)
    y = np.sin(x)  # Range will be from -1 to 1
    y_normalized = (y + 1) / 2  # Now in [0, 1]
    return begin + (end - begin) * y_normalized
