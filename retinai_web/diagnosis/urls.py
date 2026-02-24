from django.urls import path
from .import views

urlpatterns = [
    path("home/", views.home, name="home"),  # Homepage
    path("upload/", views.upload_image, name="upload_image"),  # Upload endpoint
]
