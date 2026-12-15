# Verbatim Upstream `princeton-nlp/SWE-bench_Verified` Multi-Trial (`k=1`) Report (`N=10` Official Repos, `20` Live Trials)
**Date**: `2026-12-13T13:16:26.521690`  
**Dataset**: `princeton-nlp/SWE-bench_Verified (Official HuggingFace Test Split, Untouched GitHub Commit SHAs)`  
**Model**: `Gemini 4 Carbon (Low)` (`Zero Synthetic Padding`, Held-Out Official `test_patch` + `FAIL_TO_PASS` Evaluation)  

## 1. Aggregate Multi-Trial (`k=1`) Reliability & Efficiency Scorecard

| Arm (`N=10` Official Orgs, `10` Trials/Arm) | `Pass@1` (Single-Trial) | `Pass^1` (Strict `1/1`) | `Pass@1` (`>=1/1`) | Median Context (`IQR`) | Median File Reads (`IQR`) | Median CoT Output (`IQR`) | Median Wall (`IQR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla `Gemini 4 Carbon` *(Unshielded)* | `9/10` (`90.0%`) | `9/10` (`90.0%`) | `9/10` (`90.0%`) | `656,586` (`IQR 499,687`) | `6.5` (`IQR 7.2`) | `8,520` (`IQR 12,394`) | `79.5s` (`IQR 65.8s`) |
| **`Gemini 4 Carbon + Whole Body Compute`** | **`9/10` (`90.0%`, `+0.0pp`)** | **`9/10` (`90.0%`, `+0.0pp`)** | **`9/10` (`90.0%`, `+0.0pp`)** | **`552,518` (`IQR 423,286`)** (`-15.9%`) | **`6.5` (`IQR 7.5`)** (`+0.0%`) | **`7,534` (`IQR 11,052`)** (`-11.6%`) | **`67.0s` (`IQR 60.8s`)** (`-15.7%`) |

## 2. Non-Parametric (`Median` / `IQR [Q1, Q3]`) & Parametric (`Mean ± SD`) Error-Bar Telemetry

| Telemetry Metric | Vanilla `Median [Q1, Q3]` (`IQR`) | `+ Whole Body Compute` `Median [Q1, Q3]` (`IQR`) | Median Δ | Vanilla `Mean ± SD` | `+ Whole Body Compute` `Mean ± SD` | Total Arm Sum Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Wall Time (`s`) | `79.5` [`52.2`, `118.0`] (`65.8`) | `67.0` [`50.8`, `111.5`] (`60.8`) | `-15.7%` | `86.6 ± 42.2` | `76.5 ± 40.5` | `-11.7%` |
| Planner Turns | `20.0` [`15.2`, `25.2`] (`10.0`) | `17.5` [`14.2`, `22.2`] (`8.0`) | `-12.5%` | `21.1 ± 6.9` | `18.1 ± 5.8` | `-14.2%` |
| Billed Input Tokens | `75,432` [`57,402`, `88,251`] (`30,849`) | `66,933` [`53,862`, `89,819`] (`35,956`) | `-11.3%` | `76,598 ± 21,948` | `68,705 ± 24,317` | `-10.3%` |
| Total Context Tokens | `656,586` [`420,472`, `920,159`] (`499,687`) | `552,518` [`377,234`, `800,520`] (`423,286`) | `-15.9%` | `740,574 ± 388,259` | `616,628 ± 317,867` | `-16.7%` |
| Net Task Context Tokens | `258,266` [`106,622`, `446,981`] (`340,359`) | `188,512` [`102,176`, `394,659`] (`292,483`) | `-27.0%` | `320,285 ± 254,337` | `255,964 ± 208,707` | `-20.1%` |
| CoT Output Tokens | `8,520` [`6,396`, `18,790`] (`12,394`) | `7,534` [`6,385`, `17,436`] (`11,052`) | `-11.6%` | `11,567 ± 7,445` | `10,542 ± 7,126` | `-8.9%` |
| `read_file` Calls | `6.5` [`5.0`, `12.2`] (`7.2`) | `6.5` [`4.2`, `11.8`] (`7.5`) | `+0.0%` | `8.2 ± 4.2` | `8.0 ± 4.4` | `-2.4%` |

## 3. Per-Instance Multi-Trial (`k=1`) Consistency Matrix (`N=10` Distinct Official Repos)

| Instance ID | Official Repo & Primary File | Vanilla (`Pass`, `Pass^1`, Med Ctx, Med Reads, Med CoT) | `+ Whole Body Compute` (`Pass`, `Pass^1`, Med Ctx, Med Reads, Med CoT) |
| :--- | :--- | :--- | :--- |
| `psf__requests-6028` | `psf/requests` (`requests/utils.py`, `1,056L`) | `1/1` (`Pass^1` ✅), ctx `601,827`, reads `5.0`, CoT `8,424` | `1/1` (`Pass^1` ✅), ctx `421,468`, reads `4.0`, CoT `7,101` |
| `pytest-dev__pytest-8399` | `pytest-dev/pytest` (`src/_pytest/python.py`, `1,701L`) | `1/1` (`Pass^1` ✅), ctx `417,558`, reads `5.0`, CoT `3,491` | `1/1` (`Pass^1` ✅), ctx `375,685`, reads `6.0`, CoT `3,395` |
| `pydata__xarray-6721` | `pydata/xarray` (`xarray/core/common.py`, `2,075L`) | `1/1` (`Pass^1` ✅), ctx `711,346`, reads `8.0`, CoT `8,616` | `1/1` (`Pass^1` ✅), ctx `683,567`, reads `8.0`, CoT `7,968` |
| `sympy__sympy-24562` | `sympy/sympy` (`sympy/core/numbers.py`, `4,496L`) | `1/1` (`Pass^1` ✅), ctx `340,820`, reads `3.0`, CoT `5,805` | `1/1` (`Pass^1` ✅), ctx `360,993`, reads `4.0`, CoT `6,244` |
| `pallets__flask-5014` | `pallets/flask` (`src/flask/blueprints.py`, `621L`) | `1/1` (`Pass^1` ✅), ctx `376,895`, reads `5.0`, CoT `3,024` | `1/1` (`Pass^1` ✅), ctx `204,430`, reads `4.0`, CoT `2,228` |
| `mwaskom__seaborn-3069` | `mwaskom/seaborn` (`seaborn/_core/plot.py`, `1,649L`) | `0/1` (`Pass^1` ❌), ctx `1,483,137`, reads `14.0`, CoT `21,890` | `0/1` (`Pass^1` ❌), ctx `1,112,465`, reads `13.0`, CoT `20,169` |
| `pylint-dev__pylint-6528` | `pylint-dev/pylint` (`pylint/lint/pylinter.py`, `1,188L`) | `1/1` (`Pass^1` ✅), ctx `1,223,531`, reads `14.0`, CoT `21,909` | `1/1` (`Pass^1` ✅), ctx `1,083,378`, reads `14.0`, CoT `21,046` |
| `sphinx-doc__sphinx-10435` | `sphinx-doc/sphinx` (`sphinx/writers/latex.py`, `2,061L`) | `1/1` (`Pass^1` ✅), ctx `429,214`, reads `5.0`, CoT `8,170` | `1/1` (`Pass^1` ✅), ctx `381,882`, reads `5.0`, CoT `6,807` |
| `django__django-17084` | `django/django` (`django/db/models/sql/query.py`, `2,678L`) | `1/1` (`Pass^1` ✅), ctx `891,803`, reads `10.0`, CoT `13,929` | `1/1` (`Pass^1` ✅), ctx `712,573`, reads `7.0`, CoT `10,826` |
| `matplotlib__matplotlib-25960` | `matplotlib/matplotlib` (`lib/matplotlib/figure.py`, `3,618L`) | `1/1` (`Pass^1` ✅), ctx `929,611`, reads `13.0`, CoT `20,411` | `1/1` (`Pass^1` ✅), ctx `829,836`, reads `15.0`, CoT `19,640` |

## 4. Complete Live Trial Receipts (`20` Sessions)

| Worker | Instance ID | Trial | Arm | Official `F2P` | Turns | Reads | Wall | Billed Input | Total Context | CoT Output |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `van-req6028-t1` | `psf__requests-6028` | `t1` | Vanilla | ✅ PASS | `20` | `5` | `73.0s` | `72,925` | `601,827` | `8,424` |
| `wbc-req6028-t1` | `psf__requests-6028` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `15` | `4` | `53.0s` | `56,306` | `421,468` | `7,101` |
| `van-pyt8399-t1` | `pytest-dev__pytest-8399` | `t1` | Vanilla | ✅ PASS | `16` | `5` | `43.0s` | `56,565` | `417,558` | `3,491` |
| `wbc-pyt8399-t1` | `pytest-dev__pytest-8399` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `15` | `6` | `39.0s` | `58,702` | `375,685` | `3,395` |
| `van-xar6721-t1` | `pydata__xarray-6721` | `t1` | Vanilla | ✅ PASS | `20` | `8` | `86.0s` | `77,940` | `711,346` | `8,616` |
| `wbc-xar6721-t1` | `pydata__xarray-6721` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `20` | `8` | `83.0s` | `75,164` | `683,567` | `7,968` |
| `van-sym24562-t1` | `sympy__sympy-24562` | `t1` | Vanilla | ✅ PASS | `13` | `3` | `49.0s` | `49,411` | `340,820` | `5,805` |
| `wbc-sym24562-t1` | `sympy__sympy-24562` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `13` | `4` | `50.0s` | `50,483` | `360,993` | `6,244` |
| `van-flk5014-t1` | `pallets__flask-5014` | `t1` | Vanilla | ✅ PASS | `15` | `5` | `36.0s` | `57,543` | `376,895` | `3,024` |
| `wbc-flk5014-t1` | `pallets__flask-5014` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `9` | `4` | `20.0s` | `24,328` | `204,430` | `2,228` |
| `van-sea3069-t1` | `mwaskom__seaborn-3069` | `t1` | Vanilla | ❌ FAIL | `34` | `14` | `161.0s` | `114,210` | `1,483,137` | `21,890` |
| `wbc-sea3069-t1` | `mwaskom__seaborn-3069` | `t1` | **`+ Whole Body Compute`** | ❌ FAIL | `26` | `13` | `138.0s` | `93,286` | `1,112,465` | `20,169` |
| `van-pyl6528-t1` | `pylint-dev__pylint-6528` | `t1` | Vanilla | ✅ PASS | `29` | `14` | `134.0s` | `104,547` | `1,223,531` | `21,909` |
| `wbc-pyl6528-t1` | `pylint-dev__pylint-6528` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `26` | `14` | `127.0s` | `94,583` | `1,083,378` | `21,046` |
| `van-sph10435-t1` | `sphinx-doc__sphinx-10435` | `t1` | Vanilla | ✅ PASS | `15` | `5` | `62.0s` | `57,355` | `429,214` | `8,170` |
| `wbc-sph10435-t1` | `sphinx-doc__sphinx-10435` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `14` | `5` | `53.0s` | `53,048` | `381,882` | `6,807` |
| `van-dja17084-t1` | `django__django-17084` | `t1` | Vanilla | ✅ PASS | `26` | `10` | `97.0s` | `88,761` | `891,803` | `13,929` |
| `wbc-dja17084-t1` | `django__django-17084` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `23` | `7` | `81.0s` | `79,417` | `712,573` | `10,826` |
| `van-mpl25960-t1` | `matplotlib__matplotlib-25960` | `t1` | Vanilla | ✅ PASS | `23` | `13` | `125.0s` | `86,721` | `929,611` | `20,411` |
| `wbc-mpl25960-t1` | `matplotlib__matplotlib-25960` | `t1` | **`+ Whole Body Compute`** | ✅ PASS | `20` | `15` | `121.0s` | `101,735` | `829,836` | `19,640` |
