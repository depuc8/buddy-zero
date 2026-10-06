"""CPI maths from reference_data.cpi_formula (Ordinance 13.5).

CPI = sum(credits_i * grade_point_i) / sum(credits_i), rounded to 2 decimals.
We only know the student's CPI and credits so far, so the grade-points earned
so far are cpi * credits (exact enough: the CPI is itself rounded to 2 dp).
"""
import math

CPI_MIN, CPI_MAX = 0.0, 10.0      # grade points run 0 (F) to 10 (AA), Ordinance 13.1


def valid_cpi(value):
    """The CPI as a float if it is a real number in 0-10, else None (15, -3, nan, 'abc')."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and CPI_MIN <= v <= CPI_MAX else None


def cpi_after(cpi_now, credits_now, spi, credits_new):
    """CPI after adding a block of credits at a given average SPI."""
    return round((cpi_now * credits_now + spi * credits_new) / (credits_now + credits_new), 2)


def spi_needed(cpi_now, credits_now, credits_new, target):
    """Average SPI needed over credits_new to reach the target CPI."""
    return round((target * (credits_now + credits_new) - cpi_now * credits_now) / credits_new, 2)


def unlock_table(cpi_now, credits_now, kb, planning_semesters):
    """SPI needed to reach the R4 CPI by the end of each future semester.

    One row per semester whose end-of-semester CPI would allow an overload in
    the next planned semester (R4: min_semester onwards).
    """
    r4 = kb["rules"]["R4_OVERLOAD"]["params"]
    sem_credits = kb["reference"]["mechanical_semester_credits"]
    best = max(kb["reference"]["grade_points"].values())
    rows, block = [], []
    for sem in planning_semesters[:-1]:
        block.append(sem)
        next_sem = sem + 1
        if next_sem < r4["min_semester"]:
            continue
        credits = sum(sem_credits[str(s)]["total"] for s in block)
        need = spi_needed(cpi_now, credits_now, credits, r4["min_cpi"])
        rows.append({"semesters": list(block), "credits": credits, "spi_needed": need,
                     "unlocks_overload_in": next_sem, "possible": need <= best})
    return rows
