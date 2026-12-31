# PR3 - Contraste de hipotesis (solo R base)
# H0: el win rate se distribuye igual en todas las disposiciones de fuerzas
# H1: al menos una disposicion difiere. Nivel de significacion: 0,05
# Uso: Rscript pr3_contraste.R participantes_limpio.csv

args <- commandArgs(trailingOnly = TRUE)
ruta <- if (length(args) > 0) args[1] else "participantes_limpio.csv"
df <- read.csv(ruta, encoding = "UTF-8")
alfa <- 0.05

# Solo grupos con al menos 5 jugadores
n <- table(df$disposicion_fuerzas)
df <- df[df$disposicion_fuerzas %in% names(n[n >= 5]), ]
df$grupo <- factor(df$disposicion_fuerzas)
print(aggregate(win_rate ~ grupo, df, function(x) {
    c(n = length(x), media = mean(x), mediana = median(x))
}))

# 1. Normalidad por grupo (Shapiro-Wilk)
p_shapiro <- tapply(df$win_rate, df$grupo, function(x) shapiro.test(x)$p.value)
print(signif(p_shapiro, 3))
normal <- all(p_shapiro > alfa)

# 2. Homocedasticidad (Levene centrado en la mediana)
df$desv <- abs(df$win_rate - ave(df$win_rate, df$grupo, FUN = median))
p_levene <- anova(lm(desv ~ grupo, df))[["Pr(>F)"]][1]
cat("Levene p =", round(p_levene, 4), "\n")

# 3. ANOVA si se cumplen los supuestos; si no, Kruskal-Wallis
if (normal && p_levene > alfa) {
    res <- anova(lm(win_rate ~ grupo, df))
    p <- res[["Pr(>F)"]][1]
    cat("ANOVA: F =", round(res[["F value"]][1], 3), " p =", round(p, 4), "\n")
} else {
    res <- kruskal.test(win_rate ~ grupo, data = df)
    p <- res$p.value
    cat("Kruskal-Wallis: H =", round(res$statistic, 3), " p =", round(p, 4), "\n")
}
cat(if (p < alfa) "Se rechaza H0\n" else "No se rechaza H0\n")

png("fig_contraste_R.png", width = 1300, height = 600, res = 120)
par(mar = c(9, 4, 2, 1))
boxplot(win_rate ~ grupo, df, las = 2, xlab = "", ylab = "Win rate")
invisible(dev.off())
