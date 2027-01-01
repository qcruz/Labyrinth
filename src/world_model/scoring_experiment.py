"""Optional shared candidate scorer. No task labels enter the forward pass."""
from collections import deque
from math import log1p
import numpy as np

NAMES = (
    'observed', 'induced', 'effective', 'frequency', 'lifetime_rate', 'recency_ticks',
    'age', 'support', 'expected', 'relative', 'inhibition', 'balance', 'load',
    'local_novelty', 'reach', 'realized', 'incoming', 'outgoing', 'strength',
    'precision', 'best_precision', 'sources', 'timing_error', 'diversity',
    'forward', 'utility', 'uncertainty', 'use_mass', 'relative_use', 'focus',
    'attenuation', 'exploration', 'novelty', 'peak_byte', 'peak_control', 'fixed_logit',
)
WIDTH = len(NAMES)
SHAPES = ((WIDTH,32), (32,), (32,16), (16,), (16,1), (1,))
PARAMS = sum(int(np.prod(s)) for s in SHAPES)
WINDOW = 32
SIGMA = .01
STEP = .006
VERSION = 'shared_mlp_v3'
METRICS = ('byte_hits','byte_trials','compression_bytes','compression_symbols',
           'byte_trial_nodes','byte_trial_edges')


def network(x, theta):
    """Rows are candidates. No connections depend on row order or graph IDs."""
    offset = 0
    for width, out in SHAPES[::2]:
        end = offset + width*out
        w = theta[offset:end].reshape(width,out)
        x = np.einsum('ij,jk->ik', x, w) + theta[end:end+out]
        if out != 1:
            x = np.tanh(x)
        offset = end + out
    return 1. / (1. + np.exp(-np.clip(6*x[:,0], -30., 30.)))


def fixed_logit(scores):
    v = np.clip(scores, .001, .999)
    return np.clip(np.log(v/(1.-v))/6., -1., 1.)


def performance(counts):
    """Differences between arms measure progress per 32 actions plus bounded gains."""
    trials = counts.get('byte_trials',0)
    hits = counts.get('byte_hits',0)
    size = counts.get('byte_trial_nodes',0)/10000 + counts.get('byte_trial_edges',0)/1000000
    efficiency = hits / max(1., trials + size)
    accuracy = hits / max(1, trials)
    compression = 1. - counts.get('compression_symbols',0)/max(1,counts.get('compression_bytes',0))
    if not counts.get('compression_bytes'):
        compression = 0.
    progress = 100. * counts.get('frontier_wins',0) * WINDOW / max(1,counts['actions'])
    return dict(progress=progress, accuracy=accuracy, compression=compression,
                efficiency=efficiency, score=progress+accuracy+compression+efficiency)


def compact_log(value):
    return min(1., log1p(value)/10.)


class ScoringExperiment:
    """Mirrored parameter search on the actual trajectory, independent RNG."""
    def __init__(self, saved=None):
        saved = saved or {}
        if saved.get('version') in ('shared_mlp_v1','shared_mlp_v2'):
            # Old residual weights have different inputs and output semantics.
            saved = {}
        if saved and saved['version'] != VERSION:
            raise ValueError('Incompatible scoring experiment')
        self.seed = saved.get('seed', 17329)
        rng = np.random.default_rng(self.seed)
        self.theta = np.zeros(PARAMS)
        # A monotonic warm start through one hidden unit per layer. All
        # connections, including this path, remain independently trainable.
        first, _, second, _, output, _ = np.split(self.theta,
            np.cumsum([int(np.prod(shape)) for shape in SHAPES])[:-1])
        a = first.reshape(SHAPES[0])
        b = second.reshape(SHAPES[2])
        a[:,1:] = rng.normal(0,.18,a[:,1:].shape)
        b[:,1:] = rng.normal(0,.18,b[:,1:].shape)
        a[-1,0] = b[0,0] = output[0] = 1.
        if saved:
            self.theta[:] = saved['weights']
        self.pairs = saved.get('pairs',0)
        self.updates = saved.get('updates',0)
        self.first = saved.get('first')
        self.history = deque(saved.get('history',()),maxlen=64)
        self.counts = dict(saved.get('counts',{}))
        self.tier = saved.get('tier')
        self.blocked = set()
        # Sample complete control decisions for offline equation extraction.
        self.samples = deque(saved.get('samples',()),maxlen=32)
        self.votes = {}
        self._trial()

    def _trial(self):
        rng = np.random.default_rng([self.seed,self.pairs])
        self.direction = rng.choice([-1.,1.],PARAMS)
        self.trial = self.theta + (SIGMA if self.first is None else -SIGMA)*self.direction

    def reset_pair(self):
        self.first = self.tier = None
        self.counts = {}
        self._trial()

    def tick(self, unique, passes, rounds, *, tier=None, review=False,
             forced=False, advanced=False, acted=True, measurements=()):
        """One training action. Keep a question entirely on one trial arm."""
        if self.tier != tier:
            self.reset_pair()
            self.tier = tier
        c = self.counts
        def add(key, n):
            c[key] = c.get(key,0) + n
        add('actions',int(acted))
        if not review and not forced:
            for key, delta in zip(METRICS, measurements):
                add(key, delta)
        if not rounds:
            return
        frontier = not review and not forced
        add('rounds',rounds)
        add('frontier_rounds',rounds if frontier else 0)
        add('frontier_wins',passes if frontier else 0)
        add('passes',passes)
        add('unique',unique)
        add('reviews',passes if review else 0)
        if c['actions'] < WINDOW or not c['frontier_rounds']:
            if advanced:
                self.reset_pair()
            return
        parts = performance(c)
        score = parts['score']
        self.history.append(dict(pair=self.pairs, tier=tier,
                                 arm='+' if self.first is None else '-',
                                 **parts, **c))
        if self.first is None:
            self.first = score
        else:
            advantage = np.tanh((self.first - score)/20.)
            if advantage:
                self.theta = np.clip(self.theta + STEP*advantage*self.direction,-2.,2.)
                self.updates += 1
            self.first = None
            self.pairs += 1
        self.counts = {}
        if advanced:
            self.first = self.tier = None
        self._trial()

    def vote(self, dst, edge, error, weight, precision):
        if weight <= 1e-10:
            return
        v = self.votes.get(dst)
        if v is None:
            v = self.votes[dst] = [0.]*8
        v[0] += weight
        v[1] += weight*(edge[7] if len(edge)>7 else 0.)
        v[2] += weight*edge[2]
        v[3] += weight*precision
        v[4] = max(v[4],precision)
        v[5] += 1.
        v[6] += weight*error
        v[7] += weight*weight

    def apply(self, graph, features, base):
        m = graph.memory
        paths = graph.novelty_paths
        from .potential import ACTIVE_CONTROLS, relative_use
        eligible = set(ACTIVE_CONTROLS).difference(self.blocked)
        # Keep dormant content out of the batch. A control can be useful
        # before the graph has observed a transition to it.
        mask = base > 0.
        for n in ACTIVE_CONTROLS:
            mask[m.slot[n]] = n in eligible
        indices = np.flatnonzero(mask)
        peak_byte = max((m.forward[m.slot[n]] for n in range(256) if n in m.slot), default=0.)
        peak_control = max((m.forward[m.slot[n]] for n in eligible), default=0.)
        controls = []
        x = np.empty((len(indices), WIDTH))
        prior = fixed_logit(base[indices])
        for k,j in enumerate(indices):
            node = m.ids[j]
            if node in eligible:
                controls.append(k)
            support,novelty,activation,inhib,expected = features[j,:5]
            age = max(0,graph.clock - graph.created.get(node,0))
            total,real,strength,precision,best,count,error,sq = self.votes.get(node,(0.,)*8)
            norm = max(1e-12,total)
            idx = paths.index.get(node)
            local = float(paths.local[idx]) if idx is not None else 2*novelty
            reach = paths.reachable.get(node,0.)
            x[k] = (
                m.activation[j], graph.induced.get(node,(0.,))[0], activation,
                compact_log(m.fire_freq[j]), min(1.,graph.use[node]/(age+1)),
                compact_log(max(0,graph.clock-graph.last[node])),compact_log(age),
                compact_log(support),compact_log(expected),compact_log(support/(1.+expected)),
                compact_log(inhib),(support-inhib)/max(1e-12,support+inhib),
                compact_log(graph.impulse_state(node)[1]),local,reach,real/norm,
                compact_log(graph.in_count.get(node,0)),compact_log(self.outgoing.get(node,0)),
                compact_log(strength/norm),precision/norm,best,compact_log(count),
                min(1.,error/norm),total*total/max(1e-30,count*sq),
                m.forward[j],features[j,5],features[j,6],compact_log(graph.activation_use[node]),
                relative_use(graph.activation_use[node],graph.use[node]),graph.focus.get(node,0.),
                graph.attenuation.get(node,0.),graph.exploration,novelty,peak_byte,peak_control,prior[k])
        np.clip(x,-1.,1.,out=x)
        result = np.zeros_like(base)
        result[indices] = network(x,self.trial)
        if graph.clock % 8 == 0 and len(controls) > 1:
            self.samples.append(x[controls].tolist())
        return result

    def begin(self, graph):
        self.votes.clear()
        if getattr(self,'projection',None) != getattr(graph.novelty_paths,'built',-1) or not hasattr(self,'outgoing'):
            paths = graph.novelty_paths
            self.projection = paths.built if paths is not None else -1
            self.outgoing = {} if paths is None else dict(zip(paths.ids,
                np.bincount(paths.src,minlength=len(paths.ids)).tolist()))

    def status(self):
        return dict(version=VERSION, pairs=self.pairs, updates=self.updates, actions=self.counts.get('actions',0),
                    arm='+' if self.first is None else '-', window=WINDOW,
                    last=self.history[-1] if self.history else None)

    def save(self):
        return dict(version=VERSION, seed=self.seed, weights=self.theta.tolist(),
                    pairs=self.pairs, updates=self.updates, first=self.first,
                    tier=self.tier, counts=self.counts.copy(), history=list(self.history), samples=list(self.samples))

    def report(self):
        """Fit a small readable quadratic approximation to the learned score."""
        result = dict(version=VERSION, features=NAMES, shapes=SHAPES,
                      weights=self.theta.tolist(), history=list(self.history),
                      status=self.status(), samples=sum(map(len,self.samples)),
                      window_minimum=WINDOW, review_credit=0, forced_credit=0,
                      objective='frontier_per_32_v3', parameters=PARAMS)
        if result['samples']<128 or len(self.samples)<4 or not self.updates:
            return result
        x = np.vstack(self.samples)
        ends = np.cumsum([len(group) for group in self.samples])
        y = network(x,self.theta)
        cut = ends[len(ends)*3//4-1]
        result['control_scores'] = dict(mean=float(y.mean()),
            std=float(y.std()), minimum=float(y.min()), maximum=float(y.max()))
        names = list(NAMES)
        cols = list(x.T)
        for a in range(len(NAMES)):
            for b in range(a,len(NAMES)):
                names.append(NAMES[a]+' * '+NAMES[b])
                cols.append(x[:,a]*x[:,b])
        # Forward selection, then refit with a small ridge penalty.
        design = np.column_stack(cols)
        center = design[:cut].mean(0)
        scale = np.maximum(design[:cut].std(0),.001)
        z = (design-center)/scale
        residual = target = y[:cut]-y[:cut].mean()
        selected = []
        for _ in range(12):
            gain = abs(z[:cut].T @ residual)
            gain[selected] = 0
            if gain.max() < 1e-9:
                break
            selected.append(int(gain.argmax()))
            sub = z[:cut,selected]
            beta = np.linalg.solve(sub.T@sub + .01*np.eye(len(selected)),sub.T@target)
            residual = target - sub@beta
        if selected:
            coefficients = beta/scale[selected]
            intercept = float(y[:cut].mean()-center[selected]@coefficients)
            pred = intercept+design[cut:,selected]@coefficients
            result['approximation'] = dict(intercept=intercept, centered_terms=False,
                terms={names[j]:float(c) for j,c in zip(selected,coefficients)},
                holdout_rmse=float(np.sqrt(np.mean((pred-y[cut:])**2))),
                constant_rmse=float(np.sqrt(np.mean((y[cut:]-y[:cut].mean())**2))))
        return result
