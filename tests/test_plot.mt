// tests/test_plot.mt — the graphics module.
//
// Unlike most suites in this package, this one asserts rather than prints: an
// SVG that is missing a closing tag, contains `nan`, or draws outside its own
// canvas is broken in a way that "it ran" cannot detect. Every figure is built
// from deterministic data, so the structure is reproducible.
//
//   spid3r run tests/test_plot.mt

import "landlord/lib" as ll;
import "src/utils" as u;
import "src/plot" as P;
import { RandomState } from "src/utils";
import { Report, Canvas, LinearScale, GG, Frame } from "src/plot";

let checks = 0;

fn check(cond: bool, msg: string) {
    if not cond {
        throw "FAIL: " + msg;
    }
    checks += 1;
    print("ok   " + msg + "\n");
}

fn count_of(hay: string, needle: string) -> int {
    let n = 0;
    let i = 0;
    let m = len(needle);
    if m == 0 {
        return 0;
    }
    while i + m <= len(hay) {
        let hit = true;
        let k = 0;
        while k < m {
            if hay[i + k] != needle[k] {
                hit = false;
                k = m;
            } else {
                k += 1;
            }
        }
        if hit {
            n += 1;
            i += m;
        } else {
            i += 1;
        }
    }
    return n;
}

fn has(hay: string, needle: string) -> bool {
    return count_of(hay, needle) > 0;
}

/// Every `<svg` must be closed, and no coordinate may be NaN or infinite.
fn well_formed(svg: string, who: string) {
    check(len(svg) > 200, who + ": produces output");
    check(has(svg, "<svg xmlns="), who + ": has an svg root");
    check(count_of(svg, "<svg") == 1, who + ": exactly one svg root");
    check(count_of(svg, "</svg>") == 1, who + ": closes the svg root");
    check(not has(svg, "nan"), who + ": no NaN in output");
    check(not has(svg, "inf"), who + ": no infinity in output");
    check(not has(svg, "null"), who + ": no null leaked into output");
}

/// Every x coordinate of a drawn element must sit inside the canvas.
fn inside(svg: string, w: int, who: string) {
    let keys = list("x=\"", "cx=\"");
    let k = 0;
    let bad = 0;
    let seen = 0;
    while k < len(keys) {
        let i = 0;
        while i < len(svg) {
            let boundary = false;
            if i > 0 {
                boundary = svg[i - 1] == " ";
            }
            if boundary and i + len(keys[k]) <= len(svg) and svg[i] == keys[k][0] and
               svg[i + 1] == keys[k][1] and svg[i + 2] == keys[k][2] {
                let j = i + len(keys[k]);
                let buf = "";
                while j < len(svg) and svg[j] != "\"" {
                    buf = buf + svg[j];
                    j += 1;
                }
                let v = float(buf);
                seen += 1;
                if v < -1.0 or v > float(w) + 1.0 {
                    bad += 1;
                }
                i = j;
            } else {
                i += 1;
            }
        }
        k += 1;
    }
    check(seen > 0, who + ": has measurable coordinates");
    check(bad == 0, who + ": all x coordinates inside the canvas (" + string(seen) +
          " checked, " + string(bad) + " outside)");
}

/// Index of `needle` in `hay` at or after `start`, or -1.
fn find_from(hay: string, needle: string, start: int) -> int {
    let m = len(needle);
    let i = start;
    while i + m <= len(hay) {
        let hit = true;
        let k = 0;
        while k < m {
            if hay[i + k] != needle[k] {
                hit = false;
                k = m;
            } else {
                k += 1;
            }
        }
        if hit {
            return i;
        }
        i += 1;
    }
    return -1;
}

/// The attribute text of every `<tag ...>` element, in document order.
fn attrs_of(svg: string, tag: string) -> list {
    let out = list();
    let open = "<" + tag + " ";
    let i = find_from(svg, open, 0);
    while i >= 0 {
        let j = i + len(open);
        let buf = "";
        while j < len(svg) and svg[j] != ">" {
            buf = buf + svg[j];
            j += 1;
        }
        out.push(buf);
        i = find_from(svg, open, j);
    }
    return out;
}

/// Value of numeric attribute `name` in an attribute string, or -1 when absent.
fn attr_of(tag: string, name: string) -> float {
    let key = " " + name + "=\"";
    let i = find_from(tag, key, 0);
    if i < 0 {
        return -1.0;
    }
    let j = i + len(key);
    let buf = "";
    while j < len(tag) and tag[j] != "\"" {
        buf = buf + tag[j];
        j += 1;
    }
    return float(buf);
}

/// Raw string value of attribute `name` in an attribute string, or "".
fn attr_text(tag: string, name: string) -> string {
    let key = " " + name + "=\"";
    let i = find_from(tag, key, 0);
    if i < 0 {
        return "";
    }
    let j = i + len(key);
    let buf = "";
    while j < len(tag) and tag[j] != "\"" {
        buf = buf + tag[j];
        j += 1;
    }
    return buf;
}

/// Every number appearing in a string, in order (handles a leading minus).
fn numbers(s: string) -> list {
    let out = list();
    let i = 0;
    while i < len(s) {
        let neg = false;
        if s[i] == "-" {
            neg = true;
            i += 1;
        }
        let buf = "";
        let scanning = true;
        while i < len(s) and scanning {
            let c = s[i];
            let ok = c == "0" or c == "1" or c == "2" or c == "3" or c == "4" or
                     c == "5" or c == "6" or c == "7" or c == "8" or c == "9" or c == ".";
            if ok {
                buf = buf + c;
                i += 1;
            } else {
                scanning = false;
            }
        }
        if len(buf) > 0 {
            let v = float(buf);
            if neg {
                v = -v;
            }
            out.push(v);
        } else if not neg {
            i += 1;
        }
    }
    return out;
}

fn main() {
    println("plot — structural checks");    println("");

    // ---- scales ----------------------------------------------------------
    let s = LinearScale(0.0, 10.0, 100.0, 300.0);
    check(abs(s.map(0.0) - 100.0) < 1.0e-9, "scale: maps the domain start");
    check(abs(s.map(10.0) - 300.0) < 1.0e-9, "scale: maps the domain end");
    check(abs(s.invert(s.map(4.2)) - 4.2) < 1.0e-9, "scale: invert round-trips");
    let ticks = P.nice_ticks(0.0, 10.0, 6);
    check(len(ticks) >= 4 and len(ticks) <= 12, "ticks: a sane number of them");
    check(float(ticks[0]) <= 0.0, "ticks: start at or below the domain");
    check(float(ticks[len(ticks) - 1]) >= 10.0, "ticks: end at or above the domain");
    let ascending = true;
    let i = 1;
    while i < len(ticks) {
        if float(ticks[i]) <= float(ticks[i - 1]) {
            ascending = false;
        }
        i += 1;
    }
    check(ascending, "ticks: strictly increasing");
    check(len(P.nice_ticks(0.0, 0.3, 5)) >= 2, "ticks: handles small ranges");

    // ---- colours ---------------------------------------------------------
    check(P.mix_color("#000000", "#ffffff", 0.0) == "#000000", "colour: t=0 is the first colour");
    check(P.mix_color("#000000", "#ffffff", 1.0) == "#ffffff", "colour: t=1 is the second colour");
    check(P.mix_color("#000000", "#ffffff", 0.5) == "#808080", "colour: t=0.5 is the midpoint");
    check(P.seq_color(0.0) == "#eef4fb", "colour: sequential ramp starts light");
    check(P.seq_color(1.0) == "#123f6d", "colour: sequential ramp ends dark");
    check(P.ink_on("#123f6d") == "#ffffff", "colour: ink is white on dark fills");
    check(P.ink_on("#f7fbff") == "#1c2733", "colour: ink is dark on light fills");

    // ---- deterministic data ---------------------------------------------
    let rng = RandomState(11);
    let x = list();
    let y = list();
    let grp = list();
    i = 0;
    while i < 150 {
        let xv = rng.normal_dist(0.0, 1.0);
        x.push(xv);
        y.push(1.5 * xv - 0.4 + rng.normal_dist(0.0, 0.7));
        if xv > 0.0 {
            grp.push(1.0);
        } else {
            grp.push(0.0);
        }
        i += 1;
    }

    // ---- grammar ---------------------------------------------------------
    let g = GG(x, y);
    check(g.point() == g, "grammar: point() chains on the same object");
    check(len(g.layers) == 1, "grammar: one layer recorded");
    g.line().smooth();
    check(len(g.layers) == 3, "grammar: three layers recorded");
    let gsvg = g.svg();
    well_formed(gsvg, "grammar");
    check(count_of(gsvg, "<circle") >= 150, "grammar: one circle per point");
    check(has(gsvg, "<polyline"), "grammar: line and smooth emit polylines/lines");
    inside(gsvg, 720, "grammar");

    // ---- single figures --------------------------------------------------
    let sc = P.plot_scatter(x, y, map("title", "scatter", "smooth", true,
                                      "xlab", "x", "ylab", "y"));
    well_formed(sc, "scatter");
    check(has(sc, "scatter"), "scatter: title is rendered");
    check(count_of(sc, "<circle") >= 150, "scatter: every point is drawn");
    inside(sc, 720, "scatter");

    let scg = P.plot_scatter(x, y, map("groups", grp, "group_names", list("neg", "pos")));
    check(has(scg, "neg") and has(scg, "pos"), "scatter: legend lists the groups");
    check(has(scg, "#4c78a8") and has(scg, "#f58518"), "scatter: groups get palette colours");

    let hist = P.plot_hist(x, map("bins", 16, "density", true));
    well_formed(hist, "hist");
    check(count_of(hist, "<rect") >= 16, "hist: one bar per bin");
    inside(hist, 720, "hist");

    let bars = P.plot_bar(list("a", "b", "c"), list(2.0, 5.0, 3.0), map("title", "bars"));
    well_formed(bars, "bar");
    check(count_of(bars, "<rect") >= 3, "bar: one rect per category");
    check(has(bars, ">a<") and has(bars, ">b<"), "bar: category labels are rendered");
    inside(bars, 720, "bar");

    let bx = P.plot_box(list(x, y), map("names", list("x", "y")));
    well_formed(bx, "box");
    check(has(bx, ">x<") and has(bx, ">y<"), "box: group labels are rendered");
    check(count_of(bx, "<line") > 10, "box: whiskers and medians are lines");

    let vio = P.plot_violin(list(x, y), map("names", list("x", "y")));
    well_formed(vio, "violin");
    check(count_of(vio, "<polygon") >= 2, "violin: one density polygon per sample");

    let ecdf = P.plot_ecdf(x);
    well_formed(ecdf, "ecdf");
    check(has(ecdf, "<polyline"), "ecdf: drawn as a polyline");

    let qq = P.plot_qq(x);
    well_formed(qq, "qq");
    check(count_of(qq, "<circle") >= 150, "qq: one point per sample");
    check(has(qq, "6,4"), "qq: reference line is dashed");

    let hm = P.plot_heatmap(list(list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0)),
                            map("row_labels", list("r1", "r2"),
                                "col_labels", list("c1", "c2", "c3"),
                                "values", true));
    well_formed(hm, "heatmap");
    check(count_of(hm, "<rect") >= 6, "heatmap: one cell per value");
    check(has(hm, ">r1<") and has(hm, ">c3<"), "heatmap: row and column labels");
    inside(hm, 720, "heatmap");

    let X = list(list(1.0, 2.0, 3.0), list(2.0, 4.0, 7.0), list(1.0, 0.0, 5.0),
                 list(3.0, 3.0, 6.0), list(2.0, 5.0, 8.0));
    let corr = P.plot_corr(X, list("a", "b", "c"));
    well_formed(corr, "corr");
    check(has(corr, "Correlation"), "corr: titled");
    check(count_of(corr, "<rect") >= 9, "corr: 3x3 cells");
    inside(corr, 720, "corr");

    // ---- supervised diagnostics -----------------------------------------
    let ytrue = list();
    let ypred = list();
    let score = list();
    i = 0;
    while i < 90 {
        let s = rng.normal_dist(0.0, 1.0);
        score.push(s);
        if s > 0.0 {
            ytrue.push(1.0);
        } else {
            ytrue.push(0.0);
        }
        if s > 0.55 {
            ypred.push(1.0);
        } else {
            ypred.push(0.0);
        }
        i += 1;
    }
    let cm = P.plot_confusion(ytrue, ypred);
    well_formed(cm, "confusion");
    check(has(cm, "Confusion matrix"), "confusion: titled");
    check(has(cm, "accuracy"), "confusion: reports accuracy");

    let roc = P.plot_roc(ytrue, score);
    well_formed(roc, "roc");
    check(has(roc, "AUC = "), "roc: reports AUC");
    check(count_of(roc, "<polyline") >= 1, "roc: curve is a polyline");

    let pr = P.plot_pr(ytrue, score);
    well_formed(pr, "pr");
    check(has(pr, "average precision"), "pr: reports average precision");

    let resid = P.plot_residuals(score, score);
    well_formed(resid, "residuals");
    check(has(resid, "5,4") or has(resid, "6,4"), "residuals: zero line is dashed");

    let lc = P.plot_learning_curve(list(20.0, 40.0, 60.0), list(0.99, 0.97, 0.96),
                                   list(0.60, 0.70, 0.74));
    well_formed(lc, "learning curve");
    check(has(lc, "train") and has(lc, "validation"), "learning curve: legend");

    let vc = P.plot_validation_curve(list(0.1, 1.0, 10.0), list(0.99, 0.95, 0.80),
                                     list(0.60, 0.72, 0.55));
    well_formed(vc, "validation curve");
    check(has(vc, "validation"), "validation curve: legend");

    let imp = P.plot_importance(list("alpha", "beta", "gamma"), list(0.4, 0.85, 0.12));
    well_formed(imp, "importance");
    check(has(imp, "Feature importance"), "importance: titled");
    check(has(imp, ">beta<"), "importance: labels are rendered");
    check(count_of(imp, "<rect") >= 3, "importance: one bar per feature");

    let wf = P.plot_waterfall(list("a", "b", "c"), list(0.3, -0.2, 0.1), 0.5, 0.7);
    well_formed(wf, "waterfall");
    check(has(wf, "E[f(x)]"), "waterfall: base value marked");
    check(has(wf, "f(x) = 0.700"), "waterfall: prediction marked");

    let scr = P.plot_scree(list(0.45, 0.28, 0.12, 0.08, 0.04));
    well_formed(scr, "scree");
    check(has(scr, "cumulative") and has(scr, "individual"), "scree: two series");

    // ---- unsupervised ----------------------------------------------------
    let Xc = list();
    let lab = list();
    i = 0;
    while i < 60 {
        let a = rng.normal_dist(0.0, 0.6);
        let b = rng.normal_dist(0.0, 0.6);
        if i >= 30 {
            a = a + 3.0;
            b = b + 3.0;
        }
        Xc.push(list(a, b, a - b));
        if i < 30 {
            lab.push(0.0);
        } else {
            lab.push(1.0);
        }
        i += 1;
    }
    let sil = P.plot_silhouette(Xc, lab);
    well_formed(sil, "silhouette");
    check(has(sil, "mean = "), "silhouette: reports the mean");
    inside(sil, 720, "silhouette");

    let pp = P.plot_pairplot(Xc, list("p", "q", "r"), map("groups", lab, "cell", 120));
    well_formed(pp, "pairplot");
    check(count_of(pp, "<g transform=") == 9, "pairplot: 3x3 panels");
    check(has(pp, ">p<") and has(pp, ">r<"), "pairplot: axis labels");

    // ---- terminal fallbacks ---------------------------------------------
    let spark = P.sparkline(list(1.0, 5.0, 2.0, 9.0));
    check(len(spark) == 4, "sparkline: one glyph per value");
    check(has(spark, "█"), "sparkline: peak is a full block");
    let ah = P.ascii_hist(list(1.0, 2.0, 2.0, 3.0, 9.0), 5, 20);
    check(count_of(ah, "\n") == 5, "ascii_hist: one line per bin");

    // ---- files and reports ----------------------------------------------
    let path = "_plot_test.svg";
    let written = P.save_svg(sc, path);
    check(written == path, "save_svg: returns the path");
    let back = read_file(path);
    check(not back.is_err(), "save_svg: the file is readable");
    check(len(back.unwrap()) == len(sc), "save_svg: content is written verbatim");

    let rep = Report("report title", "subtitle text");
    rep.add("first", sc, "a caption");
    rep.add("second", hist);
    check(rep.size() == 2, "report: counts its figures");
    let page = rep.html();
    check(has(page, "<!DOCTYPE html>"), "report: is a complete page");
    check(has(page, "report title") and has(page, "subtitle text"), "report: keeps its titles");
    check(has(page, "a caption"), "report: keeps captions");
    check(count_of(page, "<svg") == 2, "report: inlines every figure");
    check(count_of(page, "</html>") == 1, "report: closes the document");
    let rpath = "_plot_test.html";
    rep.save(rpath);
    let rback = read_file(rpath);
    check(not rback.is_err(), "report: file is readable");
    check(len(rback.unwrap()) > 2000, "report: file has content");

    // ---- regressions ------------------------------------------------------
    // The histogram bins its bars and its density curve over the same range
    // the y limit was derived from. When they disagreed the curve rose above
    // the tallest bar and was clipped by the panel.
    let dvals = list();
    let di = 0;
    while di < 80 {
        dvals.push(float((di * 17) % 13) - 6.0);
        di += 1;
    }
    let dh = P.plot_hist(dvals, map("bins", 12, "density", true));
    well_formed(dh, "hist+density");
    inside(dh, 720, "hist+density");
    let top_bar = 1.0e9;
    let rects = attrs_of(dh, "rect");
    let ri = 0;
    while ri < len(rects) {
        let rw = attr_of(rects[ri], "width");
        let ry = attr_of(rects[ri], "y");
        // the background rect covers the whole canvas; bars are narrower
        if rw > 0.0 and rw < 700.0 and ry < top_bar {
            top_bar = ry;
        }
        ri += 1;
    }
    let curves = attrs_of(dh, "polyline");
    check(len(curves) >= 1, "hist+density: draws a density curve");
    let top_curve = 1.0e9;
    let ci = 0;
    while ci < len(curves) {
        let pts = numbers(attr_text(curves[ci], "points"));
        let pi = 1;
        while pi < len(pts) {
            if pts[pi] < top_curve {
                top_curve = pts[pi];
            }
            pi += 2;
        }
        ci += 1;
    }
    check(top_bar < 1.0e9, "hist+density: draws bars");
    check(top_curve >= top_bar - 0.5,
          "hist+density: the curve does not rise above the tallest bar");

    // The horizontal bar chart used to draw no x ticks at all, so the bars
    // had no readable magnitude.
    let imp2 = P.plot_importance(list("alpha", "beta", "gamma"), list(0.52, 0.25, 0.23));
    well_formed(imp2, "importance");
    inside(imp2, 720, "importance");
    check(has(imp2, ">0.0</text>"), "importance: the x axis starts at zero");
    check(has(imp2, ">0.2</text>"), "importance: the x axis has interior ticks");
    check(has(imp2, "alpha") and has(imp2, "gamma"), "importance: keeps the feature names");
    check(has(imp2, "0.520"), "importance: labels each bar with its value");

    // ---- cleanup ---------------------------------------------------------
    check(true, "done");
    println("");
    println("passed " + string(checks) + " checks");
}
