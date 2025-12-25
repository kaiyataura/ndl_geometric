from models import *
from ndl_geometric.data.dataset import *
import needle as ndl
import time

def train_one_epoch(model, train_dataloader, optimizer):
    avg_loss = 0.0
    for batch in train_dataloader:
        optimizer.reset_grad()
        energies = ndl.ops.reshape(model(batch), batch.y.shape)
        loss = ndl.summation((energies - batch.y) ** 2) / batch.y.shape[0] # L2 loss
        avg_loss += loss
        loss.backward()
        optimizer.step()
    return avg_loss / len(train_dataloader)

def val_one_epoch(model, val_dataloader):
    avg_loss = 0.0
    for batch in val_dataloader:
        energies = ndl.ops.reshape(model(batch), batch.y.shape)
        loss = ndl.summation((energies - batch.y) ** 2) / batch.y.shape[0] # L2 loss
        avg_loss += loss
    return avg_loss / len(val_dataloader)

if __name__ == "__main__":
    # setup stuff
    model = GraphModel(16, 64, num_layers=4, device=ndl.cpu())
    print("train_dataset info:")
    train_dataset = QM7Dataset("qm7.mat", [0, 1, 2, 3])
    print("validation dataset info")
    val_dataset = QM7Dataset("qm7.mat", [4])
    train_dataloader = Dataloader(train_dataset, 32, collate_fn=collate_fn) # collatefn imported from dataset
    val_dataloader = Dataloader(val_dataset, 32, collate_fn=collate_fn)

    # parameters
    num_epochs = 200
    lr = 0.0000001
    optimizer = ndl.optim.Adam(model.parameters(), lr=lr)
    
    # loss is L2, nothing fancy
    for i in range(num_epochs):
        print(f"===== epoch {i + 1} of {num_epochs} =====")
        start_train = time.time()
        avg_train_loss = train_one_epoch(model, train_dataloader, optimizer)
        end_train = time.time()
        avg_val_loss = val_one_epoch(model, val_dataloader)
        end_val = time.time()
        print(f"average train loss: {item(avg_train_loss)}, average validation loss: {item(avg_val_loss)}")
        print(f"train time: {end_train - start_train}, validation time: {end_val - end_train}")

