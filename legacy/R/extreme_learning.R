# Extreme learning derives optimal LS-estimates for weights from last hidden to output if output-neuron is linear
# Idea for a given net
#   -Invert the net i.e. target y is input and explanatories x are input
#   -For each neuron in a hidden layer
#     -compute the image of y forward-propagated in inverted net
#     -Optimize weights and bias of that net with least-squares: globally optimal local weights (like extreme-learning)
#   -Mix of forward and backward propagation and globally optimal local LS-weights



inverse_sigmoid <- function(x){
  return(-log(1/x-1))
}




# This function inverts the net and considers the target y to be the input of the inverted net
# It then propagates forward the target y through the inverted net till the output i.e. the input layer of the original net
# The idea is the following:
#   -In each layer the image of y (propagated target) is the ideal value one would like to have if the fit of the original net were perfect
#   -Stated otherwise: these are the ideal values each neuron in a hidden layer should have for a perfect fit of the target
#   -These idealized values are then used for fitting weights and biases of original net via OLS in each hidden layer
inverted_net_forwardPropagation <- function(y_train, params, list_layer_size,linear_output,atan_not_sigmoid)
{
# params<-parm

  m <- dim(y_train)[1]
  n_h <- list_layer_size$n_h
  n_y <- list_layer_size$n_y
  Z_list_inverted<-Z_listh <- vector(mode="list")
  A_list_inverted<-A_listh <- vector(mode="list")
# input of inverted net (i.e. output of original net) to first hidden of inverted (i.e. last hidden of original net)
  W <- params$W_list[[length(params$W_list)]]
  b <- params$b_list[[length(params$W_list)]]
  b_new <- matrix(rep(b, m), nrow = dim(b)[1])
# Inputs of neurons in first hidden layer of inverted net i.e. last hidden of original net
# These correspond to the outputs of the original nets
# if linear_output<-F then y must be transformed through tan or inverse_sigmoid
# Inverse transformation: tan(y_train) or inverse_sigmoid(y_train)
#   -b is subtracted from input of inverted net
#   -then inverted weights 1/W are applied
#   -equal-weight is assigned to output of each neuron in first hidden layer of inverted net i.e. 1/n_h[length(n_h)]

  A_listh[[1]]<-y_train
  if (linear_output)
  {
    Z_listh[[1]]<-t(y_train)
  } else
  {
    if (atan_not_sigmoid)
    {
      Z_listh[[1]] <- t(tan(y_train))
    } else
    {
      Z_listh[[1]] <- t(inverse_sigmoid(y_train))
    }
  }
# From hidden to hidden in inverted net
  if (length(n_h)>0)
  {
    for (i in 1:length(n_h))#i<-1
    {
      W <- params$W_list[[length(params$W_list)+1-i]]
      b <- params$b_list[[length(params$W_list)+1-i]]
      b_new <- matrix(rep(b, m), nrow = dim(b)[1])
      A_listh[[i+1]] <- (1/n_h[length(n_h)+1-i])* t(1/W) %*% (Z_listh[[i]]  - b_new)
#      A_listh[[i+1]] <-  t(1/W) %*% (Z_listh[[i]]  - b_new)
      if (atan_not_sigmoid)
      {
        Z_listh[[i+1]] <- tan(A_listh[[i+1]])
      } else
      {
        Z_listh[[i+1]] <- inverse_sigmoid(A_listh[[i+1]])
      }
    }
  } else
  {
    i<-1
  }

# Invert ordering of layers back to original net

  # revert ordering: from left to right
  for (i in 1:length(A_listh))
  {
    A_list_inverted[[i]]<-A_listh[[(1+length(A_listh))-i]]
    Z_list_inverted[[i]]<-Z_listh[[(1+length(Z_listh))-i]]
  }


  cache_inverted <- list("Z_list_inverted" = Z_list_inverted,"A_list_inverted" = A_list_inverted)

  return (cache_inverted)
}




inverted_net_forwardPropagation_old <- function(y_train, params, list_layer_size,linear_output,atan_not_sigmoid)
{
  # params<-parm

  m <- dim(y_train)[1]
  n_h <- list_layer_size$n_h
  n_y <- list_layer_size$n_y
  Z_list_inverted<-Z_listh <- vector(mode="list")
  A_list_inverted<-A_listh <- vector(mode="list")
  # input of inverted net (i.e. output) to first hidden of inverted (i.e. last hidden of original net)
  W <- params$W_list[[length(params$W_list)]]
  b <- params$b_list[[length(params$W_list)]]
  b_new <- matrix(rep(b, m), nrow = dim(b)[1])
  # Inputs of neurons in first hidden layer of inverted net i.e. last hidden of original net
  # These correspond to the outputs of the original nets
  # if linear_output<-F then y must be transformed through tan or inverse_sigmoid
  # Inverse transformation: tan(y_train) or inverse_sigmoid(y_train)
  #   -b is subtracted from input of inverted net
  #   -then inverted weights 1/W are applied
  #   -equal-weight is assigned to output of each neuron in first hidden layer of inverted net i.e. 1/n_h[length(n_h)]



  if (linear_output)
  {
    A_listh[[1]] <- (1/n_h[length(n_h)])*t(1/W) %*% (t(y_train) - b_new)
  } else
  {
    if (atan_not_sigmoid)
    {
      A_listh[[1]] <- (1/n_h[length(n_h)])*t(1/W) %*% (t(tan(y_train)) - b_new)
    } else
    {
      A_listh[[1]] <- (1/n_h[length(n_h)])*t(1/W) %*% (t(inverse_sigmoid(y_train)) - b_new)
    }
  }
  # In-cell values: apply inverse transformations
  if (atan_not_sigmoid)
  {
    Z_listh[[1]] <- tan(A_listh[[1]])
  } else
  {
    Z_listh[[1]] <- inverse_sigmoid(A_listh[[1]])
  }


  # From hidden to hidden in inverted net
  if (length(n_h)>1)
  {
    for (i in 2:length(n_h))#i<-2
    {
      W <- params$W_list[[length(params$W_list)+1-i]]
      b <- params$b_list[[length(params$W_list)+1-i]]
      b_new <- matrix(rep(b, m), nrow = dim(b)[1])
      A_listh[[i]] <- (1/n_h[length(n_h)+1-i])* t(1/W) %*% (Z_listh[[i-1]]  - b_new)
      if (atan_not_sigmoid)
      {
        Z_listh[[i]] <- tan(A_listh[[i]])
      } else
      {
        Z_listh[[i]] <- inverse_sigmoid(A_listh[[i]])
      }
    }
  } else
  {
    i<-1
  }

  # Output neurons of inverted net
  W <- params$W_list[[1]]
  b <- params$b_list[[1]]
  b_new <- matrix(rep(b, m), nrow = dim(b)[1])

  # Inputs of output neuron
  A_listh[[i+1]] <- (1/dim(params$W_list[[1]])[2])*t(1/W) %*% (Z_listh[[i]] - b_new)
  # Output of inverted neural net
  if (atan_not_sigmoid)
  {
    Z_listh[[i+1]] <- tan(A_listh[[i+1]])
  } else
  {
    Z_listh[[i+1]] <- inverse_sigmoid(A_listh[[i+1]])
  }
  # Invert ordering of layers back to original net

  # revert ordering: from left to right
  for (i in 1:length(A_listh))
  {
    A_list_inverted[[i]]<-A_listh[[(1+length(A_listh))-i]]
    Z_list_inverted[[i]]<-Z_listh[[(1+length(Z_listh))-i]]
  }


  cache_inverted <- list("Z_list_inverted" = Z_list_inverted,"A_list_inverted" = A_list_inverted)

  return (cache_inverted)
}




estimate_ols_old<-function(x_train,y_train, params, layer_size,linear_output,atan_not_sigmoid,cache_inverted,cache)
{
  params_new<-params
  cache<-forwardPropagation(x_train, params_new, list_layer_size,linear_output,atan_not_sigmoid)
  computeCost(y_train, cache)

  if (length(layer_size)>1)
  {
# Loop from output layer to all hidden layers
    for (i in 1:(length(layer_size)-1))#i<-3
    {
# Loop through all neurons of that layer
      for (j in 1:layer_size[length(layer_size)+1-i])#j<-1
      {
# Direction: from output layer back to input (opposite could be done too)
        y<-as.vector(t(cache_inverted$Z_list_inverted[[length(layer_size)+1-i]][j,]))
        x<-t(cache$A_list[[(length(layer_size))-i]])
        lm_obj<-lm(y~x)
        new_weight<-lm_obj$coefficients[1+1:ncol(x)]
        new_bias<-lm_obj$coefficients[1]
        params_new$W_list[[length(layer_size)+1-i]][j,]<-new_weight
        params_new$b_list[[length(layer_size)+1-i]][j,]<-new_bias

      }
      cache<-forwardPropagation(x_train, params_new, list_layer_size,linear_output,atan_not_sigmoid)
      computeCost(y_train, cache)
      cache_inverted<-inverted_net_forwardPropagation(y_train, params_new, list_layer_size,linear_output,atan_not_sigmoid)
    }
  } else
  {
    i<-1
  }
# From first hidden layer to input
# Loop through all neurons of first hidden layer
  for (j in 1:layer_size[1])#j<-1
  {
    y<-as.vector(t(cache_inverted$Z_list_inverted[[1]][j,]))
    x<-x_train
    lm_obj<-lm(y~x)
    new_weight<-lm_obj$coefficients[1+1:ncol(x)]
    new_bias<-lm_obj$coefficients[1]
    params_new$W_list[[1]][j,]<-new_weight
    params_new$b_list[[1]][j,]<-new_bias
  }
  cache<-forwardPropagation(x_train, params_new, list_layer_size,linear_output,atan_not_sigmoid)
  computeCost(y_train, cache)

  return(params_new)
}




estimate_ols<-function(x_train,y_train, params, layer_size,linear_output,atan_not_sigmoid,cache_inverted,cache)
{
#params<-params
  params_new<-params#params$b_list[[1]]  params$W_list[[1]]
# Input layer to first hidden
# Loop through all neurons of first hidden layer
  for (j in 1:layer_size[1])#j<-1
  {
    y<-as.vector(t(cache_inverted$Z_list_inverted[[1]][j,]))
    x<-x_train
    lm_obj<-lm(y~x)
    new_weight<-lm_obj$coefficients[1+1:ncol(x)]
    new_bias<-lm_obj$coefficients[1]
    params_new$W_list[[1]][j,]<-new_weight
    params_new$b_list[[1]][j,]<-new_bias
  }
  cache_new<-forwardPropagation(x_train, params_new, list_layer_size,linear_output,atan_not_sigmoid)
  computeCost(y_train, cache_new)

  # possible problem: equal-weighting in backpropagating image of target y...???


  if (length(layer_size)>1)
  {
    # Loop from input layer to all hidden layers
    for (i in 1:(length(layer_size)-1))#i<-1
    {
      # Loop through all neurons of that layer
      for (j in 1:layer_size[length(layer_size)+1-i])#j<-1
      {
        # Direction: from output layer back to input (opposite could be done too)
        y<-as.vector(t(cache_inverted$Z_list_inverted[[length(layer_size)+1-i]][j,]))
        x<-t(cache$A_list[[(length(layer_size))-i]])
        lm_obj<-lm(y~x)
        new_weight<-lm_obj$coefficients[1+1:ncol(x)]
        new_bias<-lm_obj$coefficients[1]
        params_new$W_list[[length(layer_size)+1-i]][j,]<-new_weight
        params_new$b_list[[length(layer_size)+1-i]][j,]<-new_bias

      }
    }
  } else
  {
    i<-1
  }

  return(params_new)
}



optim_net<-function(x_train,y_train, params, list_layer_size,linear_output,atan_not_sigmoid)
{
  cache_inverted<-inverted_net_forwardPropagation(y_train, params, list_layer_size,linear_output,atan_not_sigmoid)
  cache<-forwardPropagation(x_train, params, list_layer_size,linear_output,atan_not_sigmoid)
  computeCost(y_train, cache)
  layer_size<-c(list_layer_size$n_h,dim(y_train)[2])

  paramsh<-estimate_ols(x_train,y_train, params, layer_size,linear_output,atan_not_sigmoid,cache_inverted,cache)

  params_new<-params
  params_new$W_list[[length(layer_size)]]<-paramsh$W_list[[length(layer_size)]]
  params_new$b_list[[length(layer_size)]]<-paramsh$b_list[[length(layer_size)]]

  cache_inverted_new<-inverted_net_forwardPropagation(y_train, params_new, list_layer_size,linear_output,atan_not_sigmoid)
  cache_new<-forwardPropagation(x_train, params_new, list_layer_size,linear_output,atan_not_sigmoid)
  computeCost(y_train, cache_new)




}
