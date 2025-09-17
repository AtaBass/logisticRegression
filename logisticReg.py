import numpy as np
import matplotlib.pyplot as plt
import copy
import math

#methods
def load_data(filename):
    data = np.loadtxt(filename, delimiter=',')
    X = data[:,:2]
    y = data[:,2]
    return X, y

def plot_data(X, y, pos_label="y=1", neg_label="y=0"):
    positive = y == 1
    negative = y == 0
    
    plt.plot(X[positive, 0], X[positive, 1], 'k+', label=pos_label)
    plt.plot(X[negative, 0], X[negative, 1], 'yo', label=neg_label)


def plot_decision_boundary(w, b, X, y):
    # Credit to dibgerge on Github for this plotting code
     
    plot_data(X[:, 0:2], y)
    
    if X.shape[1] <= 2:
        plot_x = np.array([min(X[:, 0]), max(X[:, 0])])
        plot_y = (-1. / w[1]) * (w[0] * plot_x + b)
        
        plt.plot(plot_x, plot_y, c="b")
        
    else:
        u = np.linspace(-1, 1.5, 50)
        v = np.linspace(-1, 1.5, 50)
        
        z = np.zeros((len(u), len(v)))

        # Evaluate z = theta*x over the grid
        for i in range(len(u)):
            for j in range(len(v)):
                z[i,j] = sig(np.dot(map_feature(u[i], v[j]), w) + b)
        
        # important to transpose z before calling contour       
        z = z.T
        
        # Plot z = 0.5
        plt.contour(u,v,z, levels = [0.5], colors="g")

def map_feature(X1, X2):
    
    X1 = np.atleast_1d(X1)
    X2 = np.atleast_1d(X2)
    degree = 6
    out = []
    for i in range(1, degree+1):
        for j in range(i + 1):
            out.append((X1**(i-j) * (X2**j)))
    return np.stack(out, axis=1)    



def sig(z):
 
    return 1/(1+np.exp(-z))


###################

X_train, y_train = load_data("data/ex2data1.txt")

print ('shape of X_train : ' + str(X_train.shape))
print ('shape of y_train : ' + str(y_train.shape))
print ('m = %d training examples' % (len(y_train)))


plot_data(X_train, y_train[:], pos_label="Admitted", neg_label="Not admitted")

plt.ylabel('exam 2 score') 
plt.xlabel('exam 1 score') 
plt.legend(loc="upper right")
plt.show()

def sigmoid(z):
    g = 1 / (1 + np.exp(-z)) 
    return g


def compute_cost(X, y, w, b, *argv):
    m, n = X.shape

    loss_sum = 0 

    for i in range(m): 

        z_wb = 0
        #z_wb = w[0]*X[i][0]+...+w[n-1]*X[i][n-1]+b
        for j in range(n): 
            z_wb_ij = w[j]*X[i][j] 
            z_wb += z_wb_ij 

        z_wb += b 

        f_wb = sigmoid(z_wb)
        loss =  -y[i] * np.log(f_wb) - (1 - y[i]) * np.log(1 - f_wb)
        loss_sum += loss 

    total_cost = (1 / m) * loss_sum  

    return total_cost

m, n = X_train.shape

#compute cost with w and b initialized to zeros
initial_w = np.zeros(n)
initial_b = 0.
cost = compute_cost(X_train, y_train, initial_w, initial_b)
print('Cost at initial w and b (zeros): {:.3f}'.format(cost))


# 1/m * sum of (f - y)*x
def compute_gradient(X, y, w, b, *argv): 
          m, n = X.shape
          dj_dw = np.zeros(w.shape)
          dj_db = 0.

          for i in range(m):
              
              z_wb = 0
             
              for j in range(n): 
                 
                 z_wb_ij = X[i, j] * w[j]
                 z_wb += z_wb_ij

         
              z_wb += b

         
              f_wb = sigmoid(z_wb)

              #gap between calculated and real values
              dj_db_i = f_wb - y[i]

              dj_db += dj_db_i

              
              for j in range(n):
                  #* x[i][j] for W
                  dj_dw_ij = (f_wb - y[i])* X[i][j]
                  dj_dw[j] += dj_dw_ij

          # divide dj_db and dj_dw by total number of examples
          dj_dw = dj_dw / m
          dj_db = dj_db / m

          return dj_db, dj_dw


def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters, lambda_): 
    
    # num of training ex
    m = len(X)
    
    J_history = []
    w_history = []
    
    for i in range(num_iters):

        #calculate the gradien/update parameters
        dj_db, dj_dw = gradient_function(X, y, w_in, b_in, lambda_)   

        # W = W - alpha*derivative of J
        w_in = w_in - alpha * dj_dw               
        b_in = b_in - alpha * dj_db              
       
        
        if i<100000:       
            cost =  cost_function(X, y, w_in, b_in, lambda_)
            J_history.append(cost)

        
        if i% math.ceil(num_iters/10) == 0 or i == (num_iters-1):
            w_history.append(w_in)
            print(f"Iteration {i:4}: Cost {float(J_history[-1]):8.2f}   ")
        
    return w_in, b_in, J_history, w_history #return w and J,w history for graphing

np.random.seed(1)
initial_w = 0.01 * (np.random.rand(2) - 0.5)
initial_b = -8

#setup for gd
iterations = 10000
alpha = 0.001

w,b, J_history,_ = gradient_descent(X_train ,y_train, initial_w, initial_b, 
                                   compute_cost, compute_gradient, alpha, iterations, 0)


plot_decision_boundary(w, b, X_train, y_train)
plt.ylabel('exam 2 score') 
plt.xlabel('exam 1 score') 
plt.legend(loc="upper right")
plt.show()

def predict(X, w, b): 
          # num of ex
          m, n = X.shape   
          p = np.zeros(m)

          #loop over each example
          for i in range(m):   
                 
                 z_wb = 0
                 #loop over each feature
                 for j in range(n): 
                     
                     z_wb_ij = X[i, j] * w[j]
                     z_wb += z_wb_ij

             
                 z_wb += b

            
                 f_wb = sigmoid(z_wb)
                #the prediction for that training example 
                 p[i] = f_wb >= 0.5
           
          return p


p = predict(X_train, w,b)
print('Train Accuracy: %f'%(np.mean(p == y_train) * 100))