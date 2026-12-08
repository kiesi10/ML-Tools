


rm(list=ls())
###################################################
### code chunk number 1: init
###################################################
# Load all relevant packages

inst_pack<-rownames(installed.packages())
if (!"fGarch"%in%inst_pack)
  install.packages("fGarch")
if (!"xts"%in%inst_pack)
  install.packages("xts")

if (!"neuralnet"%in%inst_pack)
  install.packages("neuralnet")

# Use iml package for classic XAI approaches see: https://cran.r-project.org/web/packages/iml/vignettes/intro.html

library(neuralnet)
library(fGarch)
library(xts)

source(paste(getwd(),"/OLPD_generic_calculate.R",sep=""))

#############################################################################################################
# Load Bitcoin data
path.dat<-paste(getwd(),"/Data/",sep="")
#path.dat<-paste(path.main,"/Exercises/Erste Woche/Data/",sep="")


load(paste(path.dat,"bitcoin.Rdata",sep=""))

#-------------------
head(dat)
tail(dat)
#-------------------
# Plot  data


# plot last, bid and ask in single figure names(dat)
par(mfrow=c(2,2))
plot(dat$Bid,col=1,main="Prices")
plot(log(dat$Bid),col=1,on=1,main="Log-prices")  #tail(dat$Bid)
plot(diff(log(dat$Bid)),col=1,on=1,main="Log-returns")
plot(log(dat$Volume),col=1,on=1,main="Log-volumes")

#----------------------
# Classic linear regression: applied to Bid-prices
# Specify target and explanatory data: we use first six lags based on above data analysis
x<-ret<-na.omit(diff(log(dat$Bid)))
x_level<-log(dat$Bid)
data_mat<-cbind(x,lag(x),lag(x,k=2),lag(x,k=3),lag(x,k=4),lag(x,k=5),lag(x,k=6))
# Check length of time series before na.exclude
dim(data_mat)
data_mat<-na.exclude(data_mat)
# Check length of time series after removal of NAs
dim(data_mat)
head(data_mat)
tail(data_mat)

#--------------------------------------------------------------------
# Specify in- and out-of-sample episodes
in_out_sample_separator<-index(dat)[nrow(dat)]

target_in<-data_mat[paste("/",in_out_sample_separator,sep=""),1]
tail(target_in)
explanatory_in<-data_mat[paste("/",in_out_sample_separator,sep=""),2:ncol(data_mat)]
tail(explanatory_in)

lm_obj<-lm(target_in~explanatory_in)

summary(lm_obj)

train<-cbind(target_in,explanatory_in)

#-------------------------------------------------------------------------------
# Scaling data for neural net

# Scaling data for the NN
maxs <- apply(data_mat, 2, max)
mins <- apply(data_mat, 2, min)
# Transform data into [0,1]
scaled <- scale(data_mat, center = mins, scale = maxs - mins)

apply(scaled,2,min)
apply(scaled,2,max)
#-----------------
# Train-test split
# Train-test split
train_set_xts <- scaled[paste("/",in_out_sample_separator,sep=""),]
test_set_xts <- scaled[paste(in_out_sample_separator,"/",sep=""),]


train_set<-as.matrix(train_set_xts)
test_set<-as.matrix(test_set_xts)
#-----------------------------------

colnames(train_set)<-paste("lag",0:(ncol(train_set)-1),sep="")
n <- colnames(train_set)
# Model: target is current bitcoin, all other variables are explanatory
f <- as.formula(paste("lag0 ~", paste(n[!n %in% "lag0"], collapse = " + ")))

# Set/fix the random seed
set.seed(1)
nn <- neuralnet(f,data=train_set,hidden=c(20,10),linear.output=F)

#------------------------------------
# Plot net
plot(nn)

neuron_vec<-c(6,4)


getLayerSize <- function(X, y, hidden_neurons) {
  n_x <- dim(X)[1]
  n_h <- hidden_neurons
  n_y <- dim(y)[1]

  size <- list("n_x" = n_x,
               "n_h" = n_h,
               "n_y" = n_y)

  return(size)
}


X_train<-X<-t(as.matrix(train_set[,2:ncol(train_set)]))
y<-y_train<-t(as.matrix(train_set[,1]))

y_train[1:10]
dim(X_train)
X_train[1,1:10]

hidden_neurons<-neuron_vec

list_layer_size<-layer_size<-getLayerSize(X, y, hidden_neurons, train=TRUE)

list_layer_size


initializeParameters <- function(X, list_layer_size){


  n_x <- list_layer_size$n_x
  n_h <- list_layer_size$n_h
  n_y <- list_layer_size$n_y

  W_list <- vector(mode="list")
  b_list <- vector(mode="list")
  W_list[[1]]<-matrix(runif(n_h[1] * n_x), nrow = n_h[1], ncol = n_x, byrow = TRUE) * 0.01
  b_list[[1]]<-matrix(rep(0, n_h[1]), nrow = n_h[1])
  i<-1
  if (length(n_h)>1)
  {
    for (i in 2:length(n_h))
    {
      W_list[[i]]<-matrix(runif(n_h[i] * n_h[i-1]), nrow = n_h[i], ncol = n_h[i-1], byrow = TRUE)* 0.01
      b_list[[i]]<-matrix(rep(0, n_h[i]), nrow = n_h[i])

    }
  }
  W_list[[i+1]]<-matrix(runif(n_y * n_h[length(n_h)]), nrow = n_y, ncol = n_h[length(n_h)], byrow = TRUE) * 0.01
  b_list[[i+1]]<- matrix(rep(0, n_y), nrow = n_y)


  params <- list("W_list" = W_list,"b_list"=b_list)

  return (params)
}

set.seed(1)

init_params <- initializeParameters(X_train, list_layer_size)

init_params


sigmoid <- function(x){
  return(1 / (1 + exp(-x)))
}


# params<-init_params
forwardPropagation <- function(X, params, list_layer_size){

  m <- dim(X)[2]
  n_h <- list_layer_size$n_h
  n_y <- list_layer_size$n_y
  Z_list <- vector(mode="list")
  A_list <- vector(mode="list")
# Input layer to first hidden
  W <- params$W_list[[1]]
  b <- params$b_list[[1]]
  b_new <- matrix(rep(b, m), nrow = n_h[1])
# Inputs of neurons in hidden layer
  Z_list[[1]] <- W %*% X + b_new
# Outputs of first hidden layer
  A_list[[1]] <- sigmoid(Z_list[[1]])

# From hidden to hidden
  if (length(n_h>1))
  {
    for (i in 2:length(n_h))
    {
      W <- params$W_list[[i]]
      b <- params$b_list[[i]]
      b_new <- matrix(rep(b, m), nrow = n_h[i])
      # Inputs of neurons in hidden layer
      Z_list[[i]] <- W %*% Z_list[[i-1]]  + b_new
      # Outputs of hidden layer
      A_list[[i]] <- sigmoid(Z_list[[i]])
    }
  }

# Output neuron
  W <- params$W_list[[i+1]]
  b <- params$b_list[[i+1]]
  b_new <- matrix(rep(b, m), nrow = n_y)

# Inputs of output neuron
  Z_list[[i+1]] <- W %*% Z_list[[i]] + b_new
  # Output of neural net
  A_list[[i+1]] <- sigmoid(Z_list[[i+1]])

  cache <- list("Z_list" = Z_list,"A_list" = A_list)

  return (cache)
}






fwd_prop <- forwardPropagation(X_train, init_params, layer_size)

cache<-fwd_prop

# https://rviews.rstudio.com/2020/07/24/building-a-neural-net-from-scratch-using-r-part-2/
computeCost <- function(X, y, cache) {
  A_out <- cache$A_list[[length(cache$A_list)]]
  forecast_error<-y-A_out
  cost <- mean(forecast_error^2)
  return (cost)
}

cost <- computeCost(X_train, y_train, fwd_prop)
cost


# Backpropagation
#params<-init_params
backwardPropagation <- function(X, y, cache, params, list_layer_size){


  m <- dim(X)[2]

  n_x <- list_layer_size$n_x
  n_h <- list_layer_size$n_h
  n_y <- list_layer_size$n_y

  dZ_list<-dZ_listh <- vector(mode="list")
  dW_list <-dW_listh<- vector(mode="list")
  db_list <-db_listh<- vector(mode="list")

# derivative of MSE at output: derivative of tanh is (1-tanh^2)
  dZ_listh[[1]]<-(cache$A_list[[length(cache$A_list)]]-y)*(1-cache$A_list[[length(cache$A_list)]])*cache$A_list[[length(cache$A_list)]]
  #  dZ_listh[[1]]<-(cache$A_list[[length(cache$A_list)]]-y)
  dW_listh[[1]]<-1/m * ( dZ_listh[[1]] %*% t(cache$A_list[[length(cache$A_list)-1]]))
  db_listh[[1]]<-matrix(1/m * sum( dZ_listh[[1]]), nrow = n_y)
  dim(dW_listh[[1]])
  dim( db_listh[[1]])
  if (length(n_h)>1)
  {
    for (i in 2:length(n_h))#i<-2
    {
# Runs backwards i.e. ordering of n_h is reversed
      dZ_listh[[i]]<-(t(params$W_list[[length(n_h)+3-i]])%*% dZ_listh[[i-1]])*(1-cache$A_list[[length(n_h)+2-i]])*cache$A_list[[length(n_h)+2-i]]
      dW_listh[[i]]<-1/m * (dZ_listh[[i]] %*% t(cache$A_list[[length(cache$A_list)-i]]))
      db_listh[[i]]<-matrix(1/m * sum( dZ_listh[[i]]), nrow = n_h[length(n_h)+2-i])
      db_listh[[i]]<-matrix(1/m * apply(dZ_listh[[i]],1,sum), nrow = n_h[length(n_h)+2-i])
    }
  }

# Input layer
  dZ_listh[[i+1]]<-(t(params$W_list[[2]])%*% dZ_listh[[i]])*(1-cache$A_list[[1]])*cache$A_list[[1]]
  dW_listh[[i+1]]<-1/m * (dZ_listh[[i+1]]%*% t(X))
  db_listh[[i+1]]<-matrix(1/m * sum( dZ_listh[[i+1]]), nrow = n_h[1])
  db_listh[[i+1]]<-matrix(1/m * apply(dZ_listh[[i+1]],1,sum), nrow = n_h[1])
# revert ordering: from left to right
  for (i in 1:length(dZ_listh))
  {
    dZ_list[[i]]<-dZ_listh[[(1+length(dZ_listh))-i]]
    dW_list[[i]]<-dW_listh[[(1+length(dW_listh))-i]]
    db_list[[i]]<-db_listh[[(1+length(db_listh))-i]]
  }

  grads <- list("dW_list" = dW_list,"db_list" = db_list)

  return(grads)
}


back_prop <- backwardPropagation(X_train, y_train, fwd_prop, init_params, layer_size)

grads<-back_prop

if (F)
{
for (i in 1:length(params$W_list))
print(dim(grads$dW_list[[i]] ))

for (i in 1:length(params$W_list))
  print(dim(updated_params$W_list[[i]] ))
}


#params<-init_params
updateParameters <- function(grads, params, learning_rate){

  updated_params<-params
  for (i in 1:length(params$W_list))
  {
    updated_params$W_list[[i]]<- updated_params$W_list[[i]]-learning_rate*grads$dW_list[[i]]
    updated_params$b_list[[i]]<- updated_params$b_list[[i]]-learning_rate*grads$db_list[[i]]
  }

  return (updated_params)
}


update_params <- updateParameters(back_prop, init_params, learning_rate = 0.01)

lapply(update_params, function(x) dim(x))

# Train the model

trainModel <- function(X, y, num_iteration, hidden_neurons, lr){

  layer_size <- getLayerSize(X, y, hidden_neurons)
  init_params <- initializeParameters(X, layer_size)
  cost_history <- c()
  pb <- txtProgressBar(min = 1, max = num_iteration, style = 3)
#i<-1
  for (i in 1:num_iteration) {
    fwd_prop <- forwardPropagation(X, init_params, layer_size)
    cost <- computeCost(X, y, fwd_prop)
    back_prop <- backwardPropagation(X, y, fwd_prop, init_params, layer_size)
    update_params <- updateParameters(back_prop, init_params, learning_rate = lr)
    init_params <- update_params
    cost_history <- c(cost_history, cost)
    setTxtProgressBar(pb, i)

    if (i %% 100 == 0) cat("Iteration", i, " | Cost: ", cost, "\n")
  }
  close(pb)

  model_out <- list("updated_params" = update_params,
                    "cost_hist" = cost_history)
  return (model_out)
}


EPOCHS = 100
HIDDEN_NEURONS = neuron_vec
LEARNING_RATE = 1

setseed<-3

set.seed(setseed)

train_model <- trainModel(X_train, y_train, hidden_neurons = HIDDEN_NEURONS, num_iteration = EPOCHS, lr = LEARNING_RATE)

ts.plot(train_model$cost_hist)

train_model$cost_hist[length(train_model$cost_hist)]

set.seed(setseed)
nn <- neuralnet(f,data=train_set,hidden=c(HIDDEN_NEURONS),linear.output=F)
plot(nn)

pr.nn <- compute(nn,train_set[,2:ncol(train_set)])

predicted_scaled<-pr.nn$net.result

# Optimum neuralnet
mean((train_set[,1]-predicted_scaled)^2)
# Optimum 'from scratch'
train_model$cost_hist[length(train_model$cost_hist)]

#----------------------------------------------------------------------------------------------


compute_number_parameters<-function(layer_size)
{
  n_h<-layer_size$n_h
  n_y<-layer_size$n_y
  n_x<-layer_size$n_x

  index<-(n_h[1] * n_x)
  index<-index+n_h[1]
  if (length(n_h)>1)
  {
    for (i in 2:length(n_h))
    {
      index<-index+n_h[i] * n_h[i-1]
      index<-index+n_h[i]
    }
  }
  index<-index+(n_y * n_h[length(n_h)])
  index<-index+n_y
  return(index)
}



translate_Parameters <- function(list_layer_size,parm)
{

  n_x <- list_layer_size$n_x
  n_h <- list_layer_size$n_h
  n_y <- list_layer_size$n_y

  W_list <- vector(mode="list")
  b_list <- vector(mode="list")
  W_list[[1]]<-matrix(parm[1:(n_h[1] * n_x)], nrow = n_h[1], ncol = n_x, byrow = TRUE)
  index<-(n_h[1] * n_x)
  b_list[[1]]<-matrix(parm[index+(1:n_h[1])], nrow = n_h[1])
  index<-index+n_h[1]

  i<-1
  if (length(n_h)>1)
  {
    for (i in 2:length(n_h))#i<-2
    {
      W_list[[i]]<-matrix(parm[index+(1:(n_h[i] * n_h[i-1]))], nrow = n_h[i], ncol = n_h[i-1], byrow = TRUE)
      index<-index+n_h[i] * n_h[i-1]
      b_list[[i]]<-matrix(parm[index+(1:n_h[i])], nrow = n_h[i])
      index<-index+n_h[i]
    }
  }
  W_list[[i+1]]<-matrix(parm[index+(1:(n_y * n_h[length(n_h)]))], nrow = n_y, ncol = n_h[length(n_h)], byrow = TRUE)
  index<-index+(n_y * n_h[length(n_h)])
  b_list[[i+1]]<- matrix(parm[index+(1:n_y)], nrow = n_y)
  index<-index+n_y
  param_list <- list("W_list" = W_list,"b_list"=b_list)

  return (param_list)
}




optimize_nlminb_net<-function(parm_init,x,y,layer_size)
{

  param_list<-translate_Parameters(layer_size,parm_init)

  fwd_prop <- forwardPropagation(x, param_list, layer_size)

  cache<-fwd_prop

  # https://rviews.rstudio.com/2020/07/24/building-a-neural-net-from-scratch-using-r-part-2/

  cost <- computeCost(x, y, fwd_prop)
  cost


  return(cost)
}

layer_size<-getLayerSize(X, y, hidden_neurons)

parm_len<-compute_number_parameters(layer_size)

set.seed(1)
parm<-parm_init<-0.1*rnorm(parm_len)
#parm<-parm_init<-rep(0.1,parm_len)
#translate_Parameters(list_layer_size,parm)

x<-X_train
y<-y_train
# Numerical optimization in R
nlmin_obj<-nlminb(parm_init,optimize_nlminb_net,x=x,y=y,layer_size=layer_size)

nlmin_obj$objective

parm_opt<-nlmin_obj$par

parm_opt_list<-translate_Parameters(list_layer_size,parm_opt)

parm_opt_list

optimize_nlminb_net(parm_opt,x,y,layer_size)



