"""訓練遙測: 成功率 / 落點誤差 / 甩幅 / 爪力-結果關聯."""
import math

class Metrics:
    def __init__(self, hole_xy=(0.28, 0.19)):
        self.hole = hole_xy
        self.tries = 0
        self.wins = 0
        self.consec_miss = 0
        self.hist = []

    def score_try(self, toy_xy, win):
        self.tries += 1
        self.wins += win
        self.consec_miss = 0 if win else self.consec_miss + 1
        err = math.dist(toy_xy, self.hole)
        self.hist.append({"err": err, "win": win})
        return err

    @property
    def win_rate(self):
        return self.wins / max(1, self.tries)

    def report(self):
        errs = [h["err"] for h in self.hist]
        avg = sum(errs) / len(errs) if errs else 0.0
        return "tries=%d wins=%d rate=%.1f%% avg_miss=%.3fm" % (
            self.tries, self.wins, 100 * self.win_rate, avg)
