from django.shortcuts import render
import os
import cv2
from django.conf import settings
from ultralytics import YOLO

# Create your views here.
model = YOLO('yolov8n.pt')

def upload_image(request):
    context = {}
    if request.method == 'POST':
        image = request.FILES['image']
        upload_path = os.path.join(settings.MEDIA_ROOT, 'uploads', image.name)
        with open(upload_path, 'wb+') as f:
            for chunk in image.chunks():
                f.write(chunk)

        img = cv2.imread(upload_path)
        results = model(img)
        result_img = results[0].plot()
        result_path = os.path.join(settings.MEDIA_ROOT, 'results', image.name)
        cv2.imwrite(result_path, result_img)
        context['result_image'] = settings.MEDIA_URL + 'results/' + image.name

    return render(request, 'upload.html', context)