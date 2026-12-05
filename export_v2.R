source_dir <- "../shiny_app/integrated_preview/three_insights"
Sys.setlocale("LC_CTYPE", "C")
d <- readRDS(file.path(source_dir, "display_data.fixed.rds"))
core <- readRDS(file.path(source_dir, "core.fixed.rds"))
Sys.setlocale("LC_CTYPE", "Korean_Korea.utf8")
dir.create("data", showWarnings = FALSE)

# 기존 PCA의 전체 점수와 loading을 앱에 필요한 작은 파일로 보관한다.
pc <- paste0("PC", seq_len(core$k))
extra <- setdiff(c("spotify_id", "track_name", "artist", "artist_name", "chart_entry_date",
  "chart_entry_year", "global_streams_90d", "global_chart_entered", "new_countries_8_90",
  "streams_first_7d", "countries_first_7d", "active_days_first_7d",
  "first_observed_country", "expanded", "artist_hit_group",
  paste0("z_", gsub("\\.", "_", core$named))), names(d))
if (length(extra)) stop(paste("Missing:", paste(extra, collapse=", ")))
keep <- unique(c("spotify_id", "track_name", "artist", "artist_name", "chart_entry_date",
  "chart_entry_year", "global_streams_90d", "global_chart_entered", "new_countries_8_90",
  "streams_first_7d", "countries_first_7d", "active_days_first_7d",
  "first_observed_country", "expanded", "artist_hit_group", pc,
  paste0("z_", gsub("\\.", "_", core$named))))
write.csv(d[keep], gzfile("data/songs_v2.csv.gz"), row.names=FALSE, fileEncoding="UTF-8")
load <- as.matrix(core$loadings)
if (nrow(load) == length(core$features)) {
  out <- data.frame(feature=core$features, load[,seq_len(core$k),drop=FALSE], check.names=FALSE)
} else {
  out <- data.frame(feature=core$features, t(load[seq_len(core$k),,drop=FALSE]), check.names=FALSE)
}
names(out)[-1] <- pc
write.csv(out, gzfile("data/loadings_v2.csv.gz"), row.names=FALSE, fileEncoding="UTF-8")
cat(nrow(d), "songs,", length(core$features), "features,", core$k, "PCs\n")
