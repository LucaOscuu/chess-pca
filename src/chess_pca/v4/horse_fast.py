"""Cavallo di Selten, simulazione vettorizzata su gruppi e incontri (stesse regole di p5_horse.simulate).

Dentro un periodo ogni soggetto gioca un solo incontro, quindi i 3 incontri di un gruppo e i 60 gruppi
si possono simulare insieme senza cambiare la dinamica. Cambia solo l'ordine delle estrazioni casuali.
Controllo di coerenza: near_tpe_share deve ridare le quote di horse.py (IR 0,9646; RL 0,2068) entro +-0,05.
"""
import numpy as np

PA_A = np.array([[0, 0, 0.], [3, 2, 2.]])
PA_B = np.array([[0, 0, 1.], [4, 4, 0.]])
END = np.array([1, 1, 1.])


def _play(rng, P, n=100):
    """P: (M, 3) probabilita' delle tre azioni per incontro. Ritorna paga media (M,3), controfattuali (M,3,2), guadagni (M,3,2)."""
    M = P.shape[0]
    a = rng.random((M, n, 3)) < P[:, None, :]
    a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2]
    a3i = a3.astype(int)
    pay = np.where((~a1)[..., None], PA_A[a3i], np.where(a2[..., None], END, PA_B[a3i]))   # (M,n,3)
    f = a.mean(1); f1, f2, f3 = f[:, 0], f[:, 1], f[:, 2]
    cf = np.zeros((M, 3, 2))
    cf[:, 0, 0] = 3 * f3; cf[:, 0, 1] = f2 + (1 - f2) * 4 * f3
    cf[:, 1, 0] = 4 * f3; cf[:, 1, 1] = 1
    cf[:, 2, 0] = f1 * (1 - f2); cf[:, 2, 1] = (1 - f1) * 2
    reached = np.stack([np.ones_like(a1), a1, ~(a1 & a2)], -1)
    earn = np.zeros((M, 3, 2))
    for act in (0, 1):
        sel = reached & (a == bool(act))
        earn[:, :, act] = (pay * sel).sum(1) / n
    return pay.mean(1), cf, earn


def simulate(rule, seed, step=0.03, forget=0.95, noise=0.02, periods=250, groups=60, track_tpe=False):
    rng = np.random.default_rng(seed)
    G = groups
    p = np.full((G, 3, 3), 0.5)            # gruppo, ruolo, soggetto
    prop = np.ones((G, 3, 3, 2))
    state = np.zeros((periods, 6))
    gg = np.repeat(np.arange(G), 3)        # indice gruppo per incontro (M = 3G)
    hits = tot = 0
    for t in range(periods):
        perm = np.argsort(rng.random((G, 3, 3)), axis=2)       # (G, ruolo, incontro) -> soggetto
        S = perm.transpose(0, 2, 1).reshape(G * 3, 3)            # (incontro, ruolo) -> soggetto
        P = np.stack([p[gg, r, S[:, r]] for r in range(3)], 1)   # (M,3)
        paym, cf, earn = _play(rng, P)
        for r in range(3):
            s = S[:, r]
            if rule == "impulse":
                newp = P[:, r] + np.sign(cf[:, r, 1] - cf[:, r, 0]) * step + rng.normal(0, noise, len(s))
            else:
                pr = forget * prop[gg, r, s] + earn[:, r]
                prop[gg, r, s] = pr
                newp = pr[:, 1] / pr.sum(1) + rng.normal(0, noise, len(s))
            p[gg, r, s] = np.clip(newp, 0, 1)
        # come in p5_horse.simulate: scelte registrate DOPO l'aggiornamento del periodo, paghe del periodo
        Q = np.stack([p[gg, r, S[:, r]] for r in range(3)], 1)
        state[t] = np.r_[Q.mean(0), paym.mean(0)]
        if track_tpe and t >= 150:
            hits += int(((Q[:, 0] > .8) & (Q[:, 1] > .8) & (Q[:, 2] < .35)).sum()); tot += len(Q)
    if track_tpe:
        return state, hits / tot
    return state


def near_tpe_share(rule, seed):
    return simulate(rule, seed, track_tpe=True)[1]
