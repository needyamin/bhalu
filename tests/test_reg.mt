import "landlord/lib" as ll;
import { BaseEstimator, BaseRegressor } from "src/core";
import "src/regression" as R;
import { LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge, SGDRegressor } from "src/regression";
import { HuberRegressor, RANSACRegressor, TheilSenRegressor, QuantileRegressor } from "src/regression";
import { DecisionTreeRegressor, RandomForestRegressor, ExtraTreesRegressor } from "src/regression";
import { GradientBoostingRegressor, AdaBoostRegressor, HistGradientBoostingRegressor } from "src/regression";
import { KNeighborsRegressor, SVR, GaussianProcessRegressor, PolynomialRegression } from "src/regression";
fn main() {
    // y = 3 + 2*x1 - 1*x2
    let X = list();
    let y = list();
    let i = 0;
    while i < 40 {
        let x1 = float(i % 10);
        let x2 = float(i / 10);
        X.push(list(x1, x2));
        y.push(3.0 + 2.0 * x1 - 1.0 * x2);
        i += 1;
    }
    let models = list(
        new LinearRegression(), new Ridge(0.001), new Lasso(0.001),
        new ElasticNet(0.001, 0.5), new BayesianRidge(), new SGDRegressor(),
        new HuberRegressor(), new RANSACRegressor(), new TheilSenRegressor(),
        new QuantileRegressor(0.5), new DecisionTreeRegressor(5), new RandomForestRegressor(10),
        new ExtraTreesRegressor(10), new GradientBoostingRegressor(20), new AdaBoostRegressor(10),
        new HistGradientBoostingRegressor(20), new KNeighborsRegressor(3), new SVR("rbf", 10.0),
        new GaussianProcessRegressor("rbf", 1.0, 1e-8, false), new PolynomialRegression(2)
    );
    let k = 0;
    while k < len(models) {
        let m = models[k];
        m.fit(X, y);
        let s = m.score(X, y);
        println(ll_pad(m.kind(), 34) + " r2=" + ll_fmt(s) + "  pred0=" + ll_fmt(m.predict(list(list(0.0, 0.0))).data[0]));
        k += 1;
    }
}
fn ll_pad(s: string, n: int) -> string {
    let out = s;
    while len(out) < n { out += " "; }
    return out;
}
fn ll_fmt(v: float) -> string {
    return ll.g6(v);
}
