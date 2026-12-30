#!/usr/bin/env Rscript
# 04_poststrat_and_figs.R
#
# Post-stratified regional estimates (survey::postStratify on OSM road tiers,
# city-clustered SEs) and publication figures for the 75-city regional lottery
# in mw_streetview joined 1-to-1 on location_id to autosense road attributes.
#
# Outputs:
#   tabs/regional_poststrat.csv, tabs/regional_poststrat.tex
#   figs/regional_poststrat.{pdf,png}
#   figs/coverage_and_road_tiers.{pdf,png}

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(readr)
  library(survey)
  library(tidyr)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
repo <- if (length(script_path) > 0) {
  normalizePath(file.path(dirname(script_path), ".."))
} else {
  normalizePath(".")
}
mw_dir <- file.path(dirname(repo), "mw_streetview", "data")
tabs_dir <- file.path(repo, "tabs")
figs_dir <- file.path(repo, "figs")
dir.create(tabs_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(figs_dir, showWarnings = FALSE, recursive = TRUE)

theme_paper <- function() {
  theme_minimal(base_size = 10.5, base_family = "sans") +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major.y = element_blank(),
      strip.text = element_text(face = "bold", size = 10),
      plot.caption = element_text(hjust = 0, size = 8.5, color = "grey35"),
      plot.title.position = "plot",
      legend.position = "bottom",
      legend.title = element_blank()
    )
}

save_evidence <- function(plot, stem, width, height) {
  ggsave(file.path(figs_dir, paste0(stem, ".pdf")), plot,
    width = width, height = height, device = cairo_pdf
  )
  ggsave(file.path(figs_dir, paste0(stem, ".png")), plot,
    width = width, height = height, dpi = 180, bg = "white"
  )
}

classify_tier <- function(osm_type, route_family) {
  case_when(
    osm_type %in% c(
      "trunk", "trunk_link", "primary", "primary_link",
      "secondary", "secondary_link", "tertiary", "tertiary_link",
      "motorway", "motorway_link"
    ) ~ "Major road",
    route_family %in% c("walking_route", "pedestrian_or_shared_street") ~
      "Walking route",
    TRUE ~ "Local street"
  )
}

short_region <- function(region) {
  recode(
    region,
    "Middle East, North Africa, Afghanistan & Pakistan" = "MENA & Pakistan"
  )
}

# 1. Load upstream mw_streetview frame + autosense release attributes ---
locs <- read_csv(file.path(mw_dir, "locations.csv.gz"), show_col_types = FALSE)
cities <- read_csv(file.path(mw_dir, "cities.csv"), show_col_types = FALSE)
attrs <- read_csv(
  file.path(repo, "data", "release", "global_streetview_road_attributes.csv.gz"),
  show_col_types = FALSE
)

reg_units <- cities %>%
  filter(regional == 1) %>%
  pull(sampling_unit)

locs_reg <- locs %>%
  filter(sampling_unit %in% reg_units) %>%
  mutate(
    region_short = short_region(region),
    road_tier = classify_tier(osm_type, route_family),
    covered = coverage_state %in% c("selected", "matched_reserve")
  )

df_reg <- locs_reg %>%
  inner_join(attrs, by = "location_id") %>%
  filter(is_road_view) %>%
  mutate(
    clear_markings = as.numeric(road_markings == "clear"),
    paved_sidewalk = as.numeric(paved_sidewalk),
    litter = as.numeric(litter),
    cracks = as.numeric(cracks),
    stratum = paste(region_short, road_tier, sep = "__")
  )

# Equal-city base weights among covered regional-lottery cities
city_counts <- df_reg %>%
  count(sampling_unit, name = "n_city")
df_reg <- df_reg %>%
  left_join(city_counts, by = "sampling_unit") %>%
  mutate(w_city = 1 / n_city)

# Population margins: OSM road-tier composition of covered lottery cities
# (each covered city has 1,000 sampled OSM points, so counts equal equal-city shares)
pop_margins <- locs_reg %>%
  filter(sampling_unit %in% unique(df_reg$sampling_unit)) %>%
  mutate(stratum = paste(region_short, road_tier, sep = "__")) %>%
  count(stratum, name = "Freq")

options(survey.lonely.psu = "adjust")
des_raw <- svydesign(
  ids = ~sampling_unit,
  strata = ~region_short,
  weights = ~w_city,
  data = df_reg,
  nest = TRUE
)
des_ps <- postStratify(des_raw, ~stratum, pop_margins)

# 2. Coverage summary across all 75 regional-lottery cities ---
cov_region <- locs_reg %>%
  group_by(region_short) %>%
  summarize(
    cities_drawn = n_distinct(sampling_unit),
    cities_covered = n_distinct(sampling_unit[sampling_unit %in% df_reg$sampling_unit]),
    coverage_pct = round(100 * mean(covered), 1),
    .groups = "drop"
  ) %>%
  left_join(
    df_reg %>% count(region_short, name = "usable_views"),
    by = "region_short"
  )

# 3. Estimate raw and post-stratified means + city-clustered SEs ---
attr_specs <- tibble::tribble(
  ~var, ~label,
  "paved_sidewalk", "Paved sidewalk",
  "clear_markings", "Clear road markings",
  "litter", "Noticeable litter",
  "cracks", "Surface cracks"
)

est_rows <- list()
for (i in seq_len(nrow(attr_specs))) {
  v <- attr_specs$var[i]
  lbl <- attr_specs$label[i]
  fml <- as.formula(paste0("~", v))

  r_df <- as_tibble(svyby(fml, ~region_short, des_raw, svymean))
  p_df <- as_tibble(svyby(fml, ~region_short, des_ps, svymean))

  est_rows[[length(est_rows) + 1]] <- tibble(
    region_short = r_df$region_short,
    attribute = lbl,
    var = v,
    estimator = "Equal-city raw",
    pct = 100 * r_df[[v]],
    se = 100 * r_df[["se"]]
  )
  est_rows[[length(est_rows) + 1]] <- tibble(
    region_short = p_df$region_short,
    attribute = lbl,
    var = v,
    estimator = "OSM post-stratified",
    pct = 100 * p_df[[v]],
    se = 100 * p_df[["se"]]
  )
}

est_long <- bind_rows(est_rows) %>%
  mutate(
    lower = pmax(0, pct - 1.96 * se),
    upper = pmin(100, pct + 1.96 * se)
  ) %>%
  left_join(cov_region, by = "region_short")

# Order regions by post-stratified paved sidewalk share
region_order <- est_long %>%
  filter(var == "paved_sidewalk", estimator == "OSM post-stratified") %>%
  arrange(pct) %>%
  pull(region_short)

# 4. Write tabs/regional_poststrat.{csv,tex} ---
ps_wide <- est_long %>%
  filter(estimator == "OSM post-stratified") %>%
  mutate(
    pct_r = round(pct, 1),
    se_r = round(se, 1)
  ) %>%
  select(region_short, var, pct_r, se_r) %>%
  pivot_wider(names_from = var, values_from = c(pct_r, se_r)) %>%
  left_join(cov_region, by = "region_short") %>%
  arrange(desc(pct_r_paved_sidewalk))

write_csv(ps_wide, file.path(tabs_dir, "regional_poststrat.csv"))

escape_tex <- function(x) gsub("&", "\\\\&", x)
fmt_cell <- function(m, s) sprintf("%.1f (%.1f)", m, s)

tex_lines <- c(
  "\\begin{table}[htbp]",
  "\\centering",
  "\\caption{OpenStreetMap post-stratified road-attribute shares in the 75-city regional lottery.}",
  "\\label{tab:regional_poststrat}",
  "\\resizebox{\\textwidth}{!}{%",
  "\\begin{tabular}{lccccccc}",
  "\\toprule",
  "Region & Cities & Cov. (\\%) & Views & Sidewalk (\\%) & Clear markings (\\%) & Litter (\\%) & Cracks (\\%) \\\\",
  "\\midrule"
)
for (i in seq_len(nrow(ps_wide))) {
  r <- ps_wide[i, ]
  tex_lines <- c(
    tex_lines,
    sprintf(
      "%s & %d/%d & %.1f & %s & %s & %s & %s & %s \\\\",
      escape_tex(r$region_short),
      r$cities_covered,
      r$cities_drawn,
      r$coverage_pct,
      format(r$usable_views, big.mark = ","),
      fmt_cell(r$pct_r_paved_sidewalk, r$se_r_paved_sidewalk),
      fmt_cell(r$pct_r_clear_markings, r$se_r_clear_markings),
      fmt_cell(r$pct_r_litter, r$se_r_litter),
      fmt_cell(r$pct_r_cracks, r$se_r_cracks)
    )
  )
}
tex_lines <- c(
  tex_lines,
  "\\bottomrule",
  "\\end{tabular}%",
  "}",
  "\\par\\smallskip\\footnotesize\\emph{Note:} Estimates post-stratify equal-city base weights to OpenStreetMap road tiers (major road, local street, walking route) across the 57 covered cities in the 75-city regional lottery ($N = 6{,}504$ usable road views). City-clustered Taylor-linearization standard errors are in parentheses. Cities shows covered over drawn cities; Cov. (\\%) is the share of all 1,000 sampled OpenStreetMap points per drawn city with a Google Street View panorama.",
  "\\end{table}"
)
writeLines(tex_lines, file.path(tabs_dir, "regional_poststrat.tex"))

# 5. Figure 1: Post-stratified vs raw regional estimates with 95% CIs ---
label_map <- cov_region %>%
  mutate(reg_label = sprintf("%s (%d/%d)", region_short, cities_covered, cities_drawn))
reg_levels <- label_map$reg_label[match(region_order, label_map$region_short)]

plot_df1 <- est_long %>%
  left_join(label_map %>% select(region_short, reg_label), by = "region_short") %>%
  mutate(
    reg_label = factor(reg_label, levels = reg_levels),
    attribute = factor(attribute, levels = attr_specs$label),
    estimator = factor(estimator, levels = c("Equal-city raw", "OSM post-stratified"))
  )

p1 <- ggplot(plot_df1, aes(x = pct, y = reg_label, color = estimator, shape = estimator)) +
  geom_pointrange(
    aes(xmin = lower, xmax = upper),
    position = position_dodge(width = 0.45),
    size = 0.4,
    linewidth = 0.5
  ) +
  facet_wrap(~attribute, ncol = 2) +
  scale_x_continuous(limits = c(0, 85), breaks = seq(0, 80, 20), labels = function(x) paste0(x, "%")) +
  scale_color_manual(values = c("Equal-city raw" = "grey55", "OSM post-stratified" = "#08519C")) +
  scale_shape_manual(values = c("Equal-city raw" = 1, "OSM post-stratified" = 16)) +
  labs(
    x = "Share of usable road views (%)",
    y = NULL
  ) +
  theme_paper()

save_evidence(p1, "regional_poststrat", width = 7.2, height = 4.8)

# 6. Figure 2: Coverage and sidewalk share by OSM road tier ---
tier_cov <- locs_reg %>%
  group_by(region_short, road_tier) %>%
  summarize(value = 100 * mean(covered), .groups = "drop") %>%
  mutate(panel = "Street View coverage (% of OSM points)")

tier_sw <- df_reg %>%
  group_by(region_short, road_tier) %>%
  summarize(value = 100 * mean(paved_sidewalk), .groups = "drop") %>%
  mutate(panel = "Paved sidewalk (% of usable views)")

tier_df <- bind_rows(tier_cov, tier_sw) %>%
  left_join(label_map %>% select(region_short, reg_label), by = "region_short") %>%
  mutate(
    reg_label = factor(reg_label, levels = reg_levels),
    road_tier = factor(road_tier, levels = c("Major road", "Local street", "Walking route")),
    panel = factor(panel, levels = c(
      "Street View coverage (% of OSM points)",
      "Paved sidewalk (% of usable views)"
    ))
  )

p2 <- ggplot(tier_df, aes(x = value, y = reg_label, color = road_tier, shape = road_tier)) +
  geom_point(size = 2.4, position = position_dodge(width = 0.45)) +
  facet_wrap(~panel, ncol = 2) +
  scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 25), labels = function(x) paste0(x, "%")) +
  scale_color_manual(values = c("Major road" = "#08519C", "Local street" = "grey30", "Walking route" = "grey65")) +
  scale_shape_manual(values = c("Major road" = 16, "Local street" = 17, "Walking route" = 15)) +
  labs(
    x = "Percent",
    y = NULL
  ) +
  theme_paper()

save_evidence(p2, "coverage_and_road_tiers", width = 7.2, height = 3.8)

# 7. Covered vs uncovered regional-lottery city diagnostic ---
city_bal <- cities %>%
  filter(regional == 1) %>%
  mutate(
    status = ifelse(
      sampling_unit %in% unique(df_reg$sampling_unit),
      "Covered (usable views)",
      "Uncovered (no usable views)"
    )
  ) %>%
  group_by(status) %>%
  summarize(
    n_cities = n(),
    median_pop_k = round(median(population_2025, na.rm = TRUE) / 1e3, 1),
    iqr_pop_k = round(IQR(population_2025, na.rm = TRUE) / 1e3, 1),
    median_road_km = round(median(road_length_km, na.rm = TRUE), 1),
    iqr_road_km = round(IQR(road_length_km, na.rm = TRUE), 1),
    .groups = "drop"
  )

write_csv(city_bal, file.path(tabs_dir, "city_coverage_balance.csv"))

bal_lines <- c(
  "\\begin{table}[htbp]",
  "\\centering",
  "\\caption{Covered versus uncovered cities in the 75-city regional lottery.}",
  "\\label{tab:city_coverage_balance}",
  "\\begin{tabular}{lrrrrr}",
  "\\toprule",
  "City status & Cities & Med. pop. (k) & IQR (k) & Med. roads (km) & IQR (km) \\\\",
  "\\midrule"
)
for (i in seq_len(nrow(city_bal))) {
  r <- city_bal[i, ]
  bal_lines <- c(
    bal_lines,
    sprintf(
      "%s & %d & %.1f & %.1f & %.1f & %.1f \\\\",
      r$status,
      r$n_cities,
      r$median_pop_k,
      r$iqr_pop_k,
      r$median_road_km,
      r$iqr_road_km
    )
  )
}
bal_lines <- c(
  bal_lines,
  "\\bottomrule",
  "\\end{tabular}",
  "\\par\\smallskip\\footnotesize\\emph{Note:} Compares the 57 regional-lottery cities with usable Street View frames against the 18 lottery cities with none, using Global Human Settlement Layer 2025 population and frozen OpenStreetMap eligible road length.",
  "\\end{table}"
)
writeLines(bal_lines, file.path(tabs_dir, "city_coverage_balance.tex"))

# 8. Write generated LaTeX macros (tabs/numbers.tex) ---
get_ps <- function(reg, col) {
  ps_wide[[col]][ps_wide$region_short == reg]
}
cov_row <- city_bal[city_bal$status == "Covered (usable views)", ]
unc_row <- city_bal[city_bal$status == "Uncovered (no usable views)", ]

macro_lines <- c(
  sprintf("\\newcommand{\\TotalImages}{%s}", format(nrow(attrs), big.mark = ",")),
  sprintf("\\newcommand{\\UsableViews}{%s}", format(sum(attrs$is_road_view), big.mark = ",")),
  sprintf("\\newcommand{\\NonRoadViews}{%s}", format(sum(!attrs$is_road_view), big.mark = ",")),
  sprintf("\\newcommand{\\LotteryCoveredCities}{%d}", cov_row$n_cities),
  sprintf("\\newcommand{\\LotteryUncoveredCities}{%d}", unc_row$n_cities),
  sprintf("\\newcommand{\\LotteryUsableViews}{%s}", format(nrow(df_reg), big.mark = ",")),
  sprintf("\\newcommand{\\CoveredMedPop}{%.1f}", cov_row$median_pop_k),
  sprintf("\\newcommand{\\UncoveredMedPop}{%.1f}", unc_row$median_pop_k),
  sprintf("\\newcommand{\\CoveredMedRoad}{%.1f}", cov_row$median_road_km),
  sprintf("\\newcommand{\\UncoveredMedRoad}{%.1f}", unc_row$median_road_km),
  sprintf("\\newcommand{\\AmericasSidewalk}{%.1f}", get_ps("Americas", "pct_r_paved_sidewalk")),
  sprintf("\\newcommand{\\AmericasSidewalkSE}{%.1f}", get_ps("Americas", "se_r_paved_sidewalk")),
  sprintf("\\newcommand{\\AmericasCov}{%.1f}", get_ps("Americas", "coverage_pct")),
  sprintf("\\newcommand{\\EuropeSidewalk}{%.1f}", get_ps("Europe & Central Asia", "pct_r_paved_sidewalk")),
  sprintf("\\newcommand{\\EuropeSidewalkSE}{%.1f}", get_ps("Europe & Central Asia", "se_r_paved_sidewalk")),
  sprintf("\\newcommand{\\EuropeCov}{%.1f}", get_ps("Europe & Central Asia", "coverage_pct")),
  sprintf("\\newcommand{\\EuropeLitter}{%.1f}", get_ps("Europe & Central Asia", "pct_r_litter")),
  sprintf("\\newcommand{\\EuropeLitterSE}{%.1f}", get_ps("Europe & Central Asia", "se_r_litter")),
  sprintf("\\newcommand{\\EuropeMarkings}{%.1f}", get_ps("Europe & Central Asia", "pct_r_clear_markings")),
  sprintf("\\newcommand{\\EuropeMarkingsSE}{%.1f}", get_ps("Europe & Central Asia", "se_r_clear_markings")),
  sprintf("\\newcommand{\\SouthAsiaSidewalk}{%.1f}", get_ps("South Asia", "pct_r_paved_sidewalk")),
  sprintf("\\newcommand{\\SouthAsiaSidewalkSE}{%.1f}", get_ps("South Asia", "se_r_paved_sidewalk")),
  sprintf("\\newcommand{\\SouthAsiaCov}{%.1f}", get_ps("South Asia", "coverage_pct")),
  sprintf("\\newcommand{\\SouthAsiaLitter}{%.1f}", get_ps("South Asia", "pct_r_litter")),
  sprintf("\\newcommand{\\SouthAsiaLitterSE}{%.1f}", get_ps("South Asia", "se_r_litter")),
  sprintf("\\newcommand{\\SouthAsiaMarkings}{%.1f}", get_ps("South Asia", "pct_r_clear_markings")),
  sprintf("\\newcommand{\\SouthAsiaMarkingsSE}{%.1f}", get_ps("South Asia", "se_r_clear_markings")),
  sprintf("\\newcommand{\\SSASidewalk}{%.1f}", get_ps("Sub-Saharan Africa", "pct_r_paved_sidewalk")),
  sprintf("\\newcommand{\\SSASidewalkSE}{%.1f}", get_ps("Sub-Saharan Africa", "se_r_paved_sidewalk")),
  sprintf("\\newcommand{\\SSACov}{%.1f}", get_ps("Sub-Saharan Africa", "coverage_pct")),
  sprintf("\\newcommand{\\SSALitter}{%.1f}", get_ps("Sub-Saharan Africa", "pct_r_litter")),
  sprintf("\\newcommand{\\SSALitterSE}{%.1f}", get_ps("Sub-Saharan Africa", "se_r_litter")),
  sprintf("\\newcommand{\\SSAMarkings}{%.1f}", get_ps("Sub-Saharan Africa", "pct_r_clear_markings")),
  sprintf("\\newcommand{\\SSAMarkingsSE}{%.1f}", get_ps("Sub-Saharan Africa", "se_r_clear_markings")),
  sprintf("\\newcommand{\\MENASidewalk}{%.1f}", get_ps("MENA & Pakistan", "pct_r_paved_sidewalk")),
  sprintf("\\newcommand{\\MENASidewalkSE}{%.1f}", get_ps("MENA & Pakistan", "se_r_paved_sidewalk")),
  sprintf("\\newcommand{\\MENACov}{%.1f}", get_ps("MENA & Pakistan", "coverage_pct")),
  sprintf("\\newcommand{\\EAPCov}{%.1f}", get_ps("East Asia & Pacific", "coverage_pct")),
  sprintf("\\newcommand{\\EAPLitter}{%.1f}", get_ps("East Asia & Pacific", "pct_r_litter")),
  sprintf("\\newcommand{\\EAPLitterSE}{%.1f}", get_ps("East Asia & Pacific", "se_r_litter")),
  sprintf("\\newcommand{\\EAPMarkings}{%.1f}", get_ps("East Asia & Pacific", "pct_r_clear_markings")),
  sprintf("\\newcommand{\\EAPMarkingsSE}{%.1f}", get_ps("East Asia & Pacific", "se_r_clear_markings")),
  sprintf("\\newcommand{\\AmericasCracks}{%.1f}", get_ps("Americas", "pct_r_cracks")),
  sprintf("\\newcommand{\\AmericasCracksSE}{%.1f}", get_ps("Americas", "se_r_cracks")),
  sprintf("\\newcommand{\\EuropeCracks}{%.1f}", get_ps("Europe & Central Asia", "pct_r_cracks")),
  sprintf("\\newcommand{\\EuropeCracksSE}{%.1f}", get_ps("Europe & Central Asia", "se_r_cracks")),
  sprintf("\\newcommand{\\SSACracks}{%.1f}", get_ps("Sub-Saharan Africa", "pct_r_cracks")),
  sprintf("\\newcommand{\\SSACracksSE}{%.1f}", get_ps("Sub-Saharan Africa", "se_r_cracks")),
  sprintf("\\newcommand{\\SouthAsiaCracks}{%.1f}", get_ps("South Asia", "pct_r_cracks")),
  sprintf("\\newcommand{\\SouthAsiaCracksSE}{%.1f}", get_ps("South Asia", "se_r_cracks"))
)
writeLines(macro_lines, file.path(tabs_dir, "numbers.tex"))

cat("Wrote tabs/regional_poststrat.{csv,tex}, tabs/city_coverage_balance.{csv,tex}, tabs/numbers.tex, and figs/*.{pdf,png}\n")
