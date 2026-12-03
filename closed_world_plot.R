args <- commandArgs(trailingOnly=TRUE)
d <- read.csv(file.path(args[1],"curves.csv"))
landscape <- read.csv(file.path(args[1],"candidates.csv"))
optimum <- min(landscape$ppl[!is.na(landscape$feasible_rank)])
png(file.path(args[1],"efficiency.png"),width=1350,height=810,res=155)
par(mar=c(4.4,4.8,3.3,1.3))
plot(NA,xlim=c(1,10),ylim=range(c(optimum - .025,d$mean_best_ppl),finite=TRUE),xlab="Queries used (including two shared starts)",ylab="Mean best development perplexity",
  main="Best model found within the query budget",xaxt="n",bty="l")
axis(1,at=1:10)
abline(v=2,col="gray70",lty=3)
abline(h=optimum,col="gray55",lty=3)
text(1.05,optimum,sprintf("Measured optimum  %.3f",optimum),pos=3,cex=.75,col="gray35")
arms <- c("random","heuristic","batch","sequential")
cols <- c("#666666","#137D6C","#BA621A","#3159A8")
for(i in seq_along(arms)){
  s <- d[d$method==arms[i],]
  lines(s$query,s$mean_best_ppl,col=cols[i],lwd=2,lty=i,type="o",pch=c(1,15,2,16)[i],cex=.75)
}
legend("topright",c("Random","Sensitivity heuristic","Batch Pi","Sequential Pi"),col=cols,lwd=2,lty=1:4,pch=c(1,15,2,16),bty="n")
invisible(dev.off())
