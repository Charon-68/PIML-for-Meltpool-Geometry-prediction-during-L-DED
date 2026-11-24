"""Fit datasheet property tables into materials/<name>.json (same schema as materials/SS316L.json).

    uv run python scripts/fit_material_props.py

k(T), cp(T): quadratic least squares (held flat above the table); rho(T) = rho_RT / (1 + a_mean(T) (T - T_RT))^3 from the mean CTE
table, fitted quadratic. Fits are valid up to the lower of the k / cp table maxima (Properties holds them flat above
that, as for 316L). Tables were read from the manufacturer PDFs and spot-checked on 2026-11-24.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

C2K = 273.15
ALLOYS = {
    "IN625": {
        "source": "Special Metals, INCONEL alloy 625 technical bulletin (2013), Tables 2-3: "
                  "https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-625.pdf",
        "rho_RT": 8440.0, "T_RT": 294.0,
        "k": [[116, 7.2], [144, 7.5], [200, 8.4], [255, 9.2], [294, 9.8], [311, 10.1], [366, 10.8], [477, 12.5],
              [589, 14.1], [700, 15.7], [811, 17.5], [922, 19.0], [1033, 20.8], [1144, 22.8], [1255, 25.2]],
        "cp": [[255, 402], [294, 410], [366, 427], [477, 456], [589, 481], [700, 511], [811, 536], [922, 565],
               [1033, 590], [1144, 620], [1255, 645], [1366, 670]],
        "cte_mean_1e6": [[366, 12.8], [477, 13.1], [589, 13.3], [700, 13.7], [811, 14.0], [922, 14.8], [1033, 15.3],
                         [1144, 15.8], [1200, 16.2]],
        "T_solidus": 1290 + C2K, "T_liquidus": 1350 + C2K,
        "latent": 290e3,
        "latent_note": "Feenstra et al. 2021 dataset column (290 J/g), for consistency with 316L/HastelloyX; open "
                       "literature spans 209-290 kJ/kg (JMatPro 209.2, arXiv 2302.03146; 2.8e5, arXiv 1903.09076)",
        "cp_note": "datasheet marks cp as calculated",
    },
    "HastelloyX": {
        "source": "Haynes International, HASTELLOY X alloy brochure (2022), physical properties (metric rows): "
                  "https://haynesintl.com/wp-content/uploads/2023/09/x-brochure.pdf",
        "rho_RT": 8220.0, "T_RT": 295.0,
        "k": [[298, 9.2], [373, 11.2], [473, 14.1], [873, 20.9], [923, 21.9], [973, 22.8], [1023, 23.8],
              [1073, 24.7], [1123, 25.7], [1173, 26.7]],
        "cp": [[295, 486], [373, 487], [473, 484], [573, 491], [673, 507], [773, 531], [873, 564], [973, 606],
               [1073, 657], [1173, 716], [1273, 784]],
        "cte_mean_1e6": [[373, 13.9], [773, 15.0], [873, 15.3], [973, 15.7], [1023, 15.9], [1073, 16.0],
                         [1123, 16.2], [1173, 16.4], [1248, 16.6]],
        "T_solidus": 1260 + C2K, "T_liquidus": 1355 + C2K,
        "latent": 276e3,
        "latent_note": "Feenstra et al. 2021 dataset column (276 J/g); no open measured value found",
        "cp_note": "",
    },
}


def fit(table, deg):
    a = np.array(table, float)
    c = np.polyfit(a[:, 0], a[:, 1], deg)[::-1]  # c0 + c1 T + c2 T^2
    pred = np.polyval(c[::-1], a[:, 0])
    resid = float(np.max(np.abs(pred - a[:, 1]) / a[:, 1]))
    return [float(x) for x in c], resid


def main() -> None:
    for name, d in ALLOYS.items():
        kc, kr = fit([r for r in d["k"] if r[0] >= 250], 2)
        cc, cr = fit(d["cp"], 2)
        cte = np.array(d["cte_mean_1e6"], float)
        rho_tab = [[d["T_RT"], d["rho_RT"]]] + [
            [T, d["rho_RT"] / (1 + a * 1e-6 * (T - d["T_RT"])) ** 3] for T, a in cte]
        rc, rr = fit(rho_tab, 2)
        t_hi = float(min(max(r[0] for r in d["k"]), max(r[0] for r in d["cp"])))
        out = {
            "material": name,
            "units": "SI: T in K, k W/(m K), cp J/(kg K), rho kg/m^3, L J/kg",
            "solid_fits": {
                "k": {"poly_in_T": kc, "max_rel_fit_error": round(kr, 4), "fit_range_K": [250, max(r[0] for r in d["k"])]},
                "cp": {"poly_in_T": cc, "max_rel_fit_error": round(cr, 4), "note": d["cp_note"]},
                "rho": {"poly_in_T": rc, "max_rel_fit_error": round(rr, 4),
                        "note": "from rho_RT and the mean-CTE table: rho = rho_RT / (1 + a (T - T_RT))^3"},
                "valid_T_K": [float(d["T_RT"]), t_hi],
                "poly_convention": "c0 + c1*T + c2*T^2",
                "source": d["source"] + " (tables spot-checked against the PDF on 2026-11-24)",
                "raw_tables": {"k": d["k"], "cp": d["cp"], "cte_mean_1e6": d["cte_mean_1e6"], "rho_RT": d["rho_RT"]},
            },
            "T_solidus_K": {"value": d["T_solidus"], "status": "datasheet melting range"},
            "T_liquidus_K": {"value": d["T_liquidus"], "status": "datasheet melting range"},
            "latent_heat_J_kg": {"value": d["latent"], "status": "source_value", "note": d["latent_note"]},
            "liquid": {"status": "approximation",
                       "note": "above the fit range k, cp are held at their values at valid_T_K[1]; liquid k is "
                               "multiplied by the liquid-conductivity factor f (as for SS316L)"},
        }
        Path(f"materials/{name}.json").write_text(json.dumps(out, indent=2))
        print(f"{name}: k fit err {kr:.3f}, cp fit err {cr:.3f}, rho fit err {rr:.4f}, valid up to {t_hi} K")


if __name__ == "__main__":
    main()
