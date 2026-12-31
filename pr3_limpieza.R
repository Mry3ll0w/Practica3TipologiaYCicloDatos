# PR3 - Limpieza de datos de torneos de Warhammer 40,000 (ListEngine)
# Uso: Rscript pr3_limpieza.R participantes.csv
# Solo usa R base. Genera participantes_limpio.csv

args <- commandArgs(trailingOnly = TRUE)
ruta <- if (length(args) > 0) args[1] else "participantes.csv"
df <- read.csv(ruta, na.strings = "", encoding = "UTF-8", stringsAsFactors = FALSE)

# Seleccion: sin duplicados y solo torneos de 2026
df <- df[!duplicated(df[c("evento_url", "jugador_id")]), ]
df <- df[format(as.Date(df$evento_fecha), "%Y") == "2026", ]

# 3.1 Valores perdidos (incluidos ceros que ocultan una lectura fallida)
for (col in c("n_unidades", "puntos_suma_unidades")) {
  df[[col]][which(df[[col]] == 0)] <- NA
}
df$coherente[is.na(df$puntos_total)] <- NA  # sin total no se puede comprobar
sin_total <- is.na(df$puntos_total)
df$puntos_total[sin_total] <- df$puntos_suma_unidades[sin_total]

# Unificacion de datos y limpieza de datos de mayor ambiguedad
df$faccion[df$faccion %in% "\u2014"] <- "Desconocida"
df$faccion[df$faccion %in% "Genestealer Cults"] <- "Genestealers Cult"
df$destacamento[is.na(df$destacamento)] <- "Desconocido"
df$disposicion_fuerzas[is.na(df$disposicion_fuerzas)] <- "Desconocida"
df$disposicion_fuerzas[grepl(",", df$disposicion_fuerzas)] <- "M\u00faltiple"

vacias <- names(df)[colSums(!is.na(df)) == 0]
cat("Columnas 100 % vacias (se eliminan):", vacias, "\n")
df <- df[, !(names(df) %in% vacias)]

# 3.2 Tipos de datos
df$evento_fecha <- as.Date(df$evento_fecha)
df$faccion <- factor(trimws(df$faccion))
df$disposicion_fuerzas <- factor(trimws(df$disposicion_fuerzas))

# 3.4 Destacamentos repetidos y variables derivadas

# Funcion para realizar la limpia de elmentos mal escritos de los destacamentos.
limpiar_destacamentos <- function(texto) {
  d <- trimws(strsplit(texto, ",")[[1]])
  clave <- gsub("[^[:alnum:]_]", "", tolower(d))
  d <- d[clave != "" & !duplicated(clave)]
  paste(sort(d, method = "radix"), collapse = ", ")
}

df$destacamento <- vapply(df$destacamento, limpiar_destacamentos, character(1),
                          USE.NAMES = FALSE)
df$n_destacamentos <- lengths(strsplit(df$destacamento, ","))
df$partidas <- df$victorias + df$derrotas + df$empates
df <- df[which(df$partidas > 0), ]
df$win_rate <- (df$victorias + 0.5 * df$empates) / df$partidas
df$percentil <- df$posicion / df$evento_n_jugadores
df$buen_resultado <- as.integer(df$win_rate > 0.5)

# 3.3 Valores extremos (criterio 1,5 x IQR): se informan, no se borran
for (col in c("evento_n_jugadores", "partidas", "win_rate")) {
  q <- quantile(df[[col]], c(0.25, 0.75))
  margen <- 1.5 * diff(q)
  cat("Extremos en", col, ":", sum(df[[col]] < q[1] - margen | df[[col]] > q[2] + margen), "\n")
}
# Creamos las funciones en base a los datos extraidos y limpios del dataset
png("fig_extremos_R.png", width = 1200, height = 500, res = 120)
par(mfrow = c(1, 3))
boxplot(df$evento_n_jugadores[!duplicated(df$evento_url)], main = "Jugadores por torneo")
boxplot(df$partidas, main = "Partidas")
boxplot(df$win_rate, main = "Win rate")
invisible(dev.off())

str(df)
write.csv(df, "participantes_limpio.csv", row.names = FALSE, na = "", fileEncoding = "UTF-8")