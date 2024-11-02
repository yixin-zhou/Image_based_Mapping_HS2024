import torch
from torchmetrics import MeanSquaredError, R2Score
from util.tool import check_array_type
import time


def model_evaluation(y_true, y_pred, valid_area_mask=None, return_type='tensor'):
    '''
    Computes the Mean Squared Error (MSE) and Root Mean Squared Error (RMSE) between the true and predicted values,
    optionally applying a valid area mask to only include specific regions.

    Parameters:
    ---------
    y_true : ndarray or torch.Tensor
        The ground truth values. It can either be a numpy array or a PyTorch tensor.

    y_pred : ndarray or torch.Tensor
        The predicted values. It can either be a numpy array or a PyTorch tensor.

    valid_area_mask : ndarray or torch.Tensor, optional
        An optional boolean mask array or tensor. Only the elements where the mask is `True` will be considered in the
        MSE and RMSE calculation. If provided, the mask will filter `y_true` and `y_pred` to focus on valid areas.

    return_type : str, optional
        Specifies the return type. `'tensor'` returns the results as PyTorch tensors, while `'float'` returns Python
        floats. The default is `'tensor'`.

    Returns:
    ---------
    dict:
        A dictionary containing the following key-value pairs:
        - `'mse'`: The mean squared error.
        - `'rmse'`: The root mean squared error.
        The type of the values depends on the `return_type` parameter:
        - If `return_type == 'tensor'`, both MSE and RMSE are returned as PyTorch tensors.
        - If `return_type == 'float'`, both are returned as Python floats.
    '''

    assert return_type in ['tensor', 'float'], "The return type must either be 'tensor' or 'float'."
    if check_array_type(y_true) == 'unknown' or check_array_type(y_pred) == 'unknown':
        raise ValueError("The input array(y_true, y_pred and valid_area_mask) should be ndarray or tensor.")

    # Convert the ndarray to torch.tensor， make sure that all the implementations are carried out on GPU
    y_true = torch.from_numpy(y_true).cuda() if check_array_type(y_true) == 'ndarray' else y_true
    y_pred = torch.from_numpy(y_pred).cuda() if check_array_type(y_pred) == 'ndarray' else y_pred

    assert y_pred.shape == y_true.shape, "The shape of two input array is different."

    if valid_area_mask is not None and check_array_type(valid_area_mask) == 'ndarray':
        mask = torch.from_numpy(valid_area_mask).cuda()
        y_true = y_true[mask]
        y_pred = y_pred[mask]

    y_true = y_true.float()
    y_pred = y_pred.float()

    mse_metric = MeanSquaredError().cuda()
    r2_metric = R2Score().cuda()

    mse = mse_metric(y_pred, y_true)
    rmse = torch.sqrt(mse)

    # reshape the y_true and y_pred to 1d, because R2Score can only accept two 1d tensor to compare
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    r2 = r2_metric(y_pred, y_true)

    if return_type == 'float':
        mse = mse.item()
        rmse = rmse.item()
        r2 = r2.item()

    return {'mse':mse, 'rmse':rmse, 'r2':r2}



if __name__ == '__main__':
    y_true = torch.randn((16000, 16000))
    y_pred = torch.randn((16000, 16000))

    # Test the function's execution time
    start_time = time.time()
    eval = model_evaluation(y_true, y_pred)
    end_time = time.time()

    print(f"Execution time: {end_time - start_time} seconds")
    print(f"MSE: {eval['mse']}, RMSE: {eval['rmse']}, R^2: {eval['r2']}")
