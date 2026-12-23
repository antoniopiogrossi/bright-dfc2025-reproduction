import unittest

import torch
from torch import nn

from bright_reproduction.training import (
    addestra_epoca,
    valida_epoca
)


class TestAggregazioneLoss(unittest.TestCase):

    def verifica_loss(self, pesi):

        device = torch.device("cpu")

        inputs = torch.zeros(3, 4, 1, 2)

        inputs[0, 0, 0, 0] = 4.0
        inputs[1, 0, 0, 0] = 4.0
        inputs[1, 2, 0, 1] = 3.0

        target = torch.tensor([
            [[0, 255]],
            [[3, 2]],
            [[255, 255]]
        ])

        loader = [
            {
                "input": inputs[i:i+1],
                "target": target[i:i+1]
            }
            for i in range(3)
        ]

        criterio = nn.CrossEntropyLoss(
            weight=pesi,
            ignore_index=255
        )

        modello = nn.Conv2d(4, 4, 1, bias=False)

        with torch.no_grad():
            modello.weight.copy_(
                torch.eye(4).reshape(4, 4, 1, 1)
            )

        optimizer = torch.optim.SGD(
            modello.parameters(),
            lr=0.0
        )

        attesa = criterio(inputs, target).item()

        train = addestra_epoca(
            modello, loader, criterio,
            optimizer, device
        )

        val = valida_epoca(
            modello, loader, criterio, device
        )

        self.assertAlmostEqual(train["loss"], attesa, places=6)
        self.assertAlmostEqual(val["loss"], attesa, places=6)

        self.assertEqual(train["pixel_validi"], 3)
        self.assertEqual(val["pixel_validi"], 3)
        self.assertEqual(val["batch_ignorati"], 1)
        self.assertEqual(val["matrice_confusione"].sum(), 3)

    def test_cross_entropy_standard(self):
        self.verifica_loss(None)

    def test_cross_entropy_pesata(self):
        self.verifica_loss(
            torch.tensor([1.0, 2.0, 5.0, 10.0])
        )


if __name__ == "__main__":
    unittest.main()