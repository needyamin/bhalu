import "src/core" as core;
import { BaseRegressor } from "src/core";
class Dummy extends BaseRegressor {
    fn new(alpha: float = 1.0) {
        self._init_reg("Dummy");
        self._params = map("alpha", alpha);
    }
    public fn fit(self, X, y = null) {
        let d = core.check_Xy("Dummy.fit", X, y);
        self.n_features_in_ = d["X"].shape[1];
        self.coef_ = list(1.0, 2.0);
        self._fitted = true;
        return self;
    }
    public fn predict(self, X) {
        let Xa = core.check_X("Dummy.predict", X);
        core.check_n_features("Dummy.predict", self, Xa);
        return core.to_1d(list(1.0, 2.0), "x");
    }
    public fn clone(self) { return self._inherit_params(new Dummy()); }
}
fn main() {
    let X = list(list(1.0, 2.0), list(3.0, 4.0), list(5.0, 6.0));
    let y = list(1.0, 2.0, 3.0);
    let m = new Dummy(0.5);
    m.fit(X, y);
    println(m.describe());
    println(string(m.is_fitted()));
    let c = m.clone();
    println(string(c.is_fitted()) + " " + c.describe());
    println(string(m.predict(X)));
    try { m.set_params(map("beta", 1.0)); } catch (e) { println(e); }
    try { m.fit(X, list(1.0)); } catch (e) { println(e); }
}
